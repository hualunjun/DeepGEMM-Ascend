"""Time the complete fused and small-operator paths with paired NPU Graph replays."""

import argparse
import csv
from contextlib import ExitStack
from time import perf_counter_ns
from pathlib import Path
from statistics import median

import torch
import torch_npu

from bench_mega_compressor import make_benchmark_case


def capture(fn, calls):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(calls):
            fn()
    graph.replay()
    torch.npu.synchronize()
    return graph


def measure(graph, replays, calls):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end) / (replays * calls)


def measure_eager(fn):
    torch.npu.synchronize()
    start = perf_counter_ns()
    output = fn()
    torch.npu.synchronize()
    elapsed_us = (perf_counter_ns() - start) / 1000
    del output
    return elapsed_us


def time_deepinfer_stages(case, writer, mode, samples, calls, replays):
    case.reset()
    ref = case.deepinfer
    projection = ref.project()
    pooled = ref.compress(projection)
    functions = [
        ('bf16_gemm_nt', ref.project),
        ('compress_and_update_state_' + ('prefill' if case.prefill else 'decode'),
         lambda: ref.compress(projection)),
        ('fused_norm_rope_cast_store_kvcache', lambda: ref.normalize_and_store(pooled)),
    ]
    batch, seq, _ = case.fused_args['x'].shape
    for name, fn in functions:
        if mode == 'graph':
            graph = capture(fn, calls)
            elapsed = [measure(graph, replays, calls) for _ in range(samples)]
            del graph
        else:
            for _ in range(5):
                measure_eager(fn)
            elapsed = [measure_eager(fn) for _ in range(samples)]
        for i, us in enumerate(elapsed):
            writer.writerow([batch, seq, case.width, name, mode, i, us])
        print(f'{mode} DeepInfer {batch}x{seq}/{case.width}B {name}={median(elapsed):.3f}us', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', choices=['deepinfer', 'decomposed'], default='deepinfer',
                        help='use the DeepInfer serving path or the decomposed diagnostic reference')
    parser.add_argument('--stages-csv', type=Path,
                        help='also time each DeepInfer call on the same inputs in isolation')
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--mode', choices=['graph', 'eager'], default='graph',
                        help='NPU Graph throughput or eager wall time until completion of one call')
    parser.add_argument('--pairs', type=int, default=11)
    parser.add_argument('--calls', type=int, default=4, help='calls captured in each graph')
    parser.add_argument('--replays', type=int, default=4)
    parser.add_argument('--min-speedup', type=float, help='exit nonzero if any case misses this ratio')
    args = parser.parse_args()
    if min(args.pairs, args.calls, args.replays) < 1:
        parser.error('pairs, calls and replays must be positive')
    if args.min_speedup is not None and args.min_speedup <= 0:
        parser.error('min-speedup must be positive')

    if args.stages_csv and (args.baseline != 'deepinfer' or args.stages_csv.resolve() == args.csv.resolve()):
        parser.error('--stages-csv requires the DeepInfer baseline and a separate output path')

    missed = []
    shapes = [('decode_b96s1', 96, 1, False), ('decode_b16s6', 16, 6, False),
              ('prefill_b1s4096', 1, 4096, True)]
    print(f'{torch.npu.get_device_name()}  torch={torch.__version__}  torch_npu={torch_npu.__version__}', flush=True)
    with ExitStack() as stack:
        stream = stack.enter_context(args.csv.open('w', newline=''))
        stage_writer = None
        if args.stages_csv:
            stage_file = stack.enter_context(args.stages_csv.open('w', newline=''))
            stage_writer = csv.writer(stage_file)
            stage_writer.writerow(['B', 'S', 'record_bytes', 'operator', 'mode', 'sample', 'us'])
        writer = csv.writer(stream)
        writer.writerow(['case', 'B', 'S', 'H', 'D', 'ratio', 'record_bytes', 'quant_backend',
                         'pair', 'first', 'calls_per_graph', 'replays', 'fused_us', 'small_ops_us', 'mode', 'baseline'])
        for name, batch, seq, prefill in shapes:
            for width in (288, 528):
                case = make_benchmark_case(batch, seq, width, prefill, args.baseline)
                case.check()
                case.reset()
                functions = (case.fused, case.small_ops)
                graphs = []
                if args.mode == 'graph':
                    graphs = [capture(fn, args.calls) for fn in functions]
                else:
                    for fn in functions:
                        for _ in range(5):
                            measure_eager(fn)
                samples = [[], []]
                for pair in range(args.pairs):
                    order = (0, 1) if pair % 2 == 0 else (1, 0)
                    case.reset()
                    torch.npu.synchronize()
                    for i in order:
                        if args.mode == 'graph':
                            elapsed = measure(graphs[i], args.replays, args.calls)
                        else:
                            elapsed = measure_eager(functions[i])
                        samples[i].append(elapsed)
                    writer.writerow([name, batch, seq, 5120, 512, 2, width, case.quant_backend,
                                     pair, ('fused', 'small_ops')[order[0]], args.calls if graphs else 0,
                                     args.replays if graphs else 0, samples[0][-1], samples[1][-1], args.mode, args.baseline])
                    stream.flush()
                fused, small = map(median, samples)
                ratio = small / fused
                print(f'{args.mode} {name} bytes={width} {case.quant_backend} fused={fused:.3f}us small={small:.3f}us '
                      f'speedup={ratio:.3f}x', flush=True)
                if args.min_speedup is not None and ratio < args.min_speedup:
                    missed.append(f'{name}/{width}B ({ratio:.3f}x)')
                del graphs, functions
                if stage_writer is not None:
                    time_deepinfer_stages(case, stage_writer, args.mode, args.pairs, args.calls, args.replays)
                del case
                torch.npu.empty_cache()
    if missed:
        raise SystemExit(f'Below {args.min_speedup:g}x: ' + ', '.join(missed))


if __name__ == '__main__':
    main()
