"""Same-input, model-ready unfused/relative-fused/global-fused Prefill timings.

Uses the user-supplied npu_golden.py on PYTHONPATH; no kernel modifications.
"""
import argparse
import json
from statistics import median

import torch
import torch_npu  # noqa: F401
import deep_gemm as dg
import deep_select
from npu_golden import inputs, _packed


def one(bound, mode, rounds, iterations):
    rows, offset = 4096, 70003
    q, kv, weights, _, _, _ = inputs(rows, bound + offset, True, 'row')
    q, kv = _packed(q), _packed(kv)
    starts = torch.full((rows,), offset, dtype=torch.int32, device='npu')
    if mode == 'causal':
        lengths = torch.arange(rows, device='npu', dtype=torch.int32) + bound - rows
        lengths[-1] = bound
    else:
        lengths = torch.full_like(starts, bound)
    args = q, kv, weights, starts, starts + lengths, bound

    def logits():
        return dg.fp8_fp4_mqa_logits(*args)

    def select(scores):
        return deep_select.topk(scores, 512, sorted=False, sorted_index=True,
            end=lengths, indices_type=torch.int32, output_idx_offset=starts,
            idx_oob_fill_value=-1, return_value=False)[1]

    def unfused():
        return select(logits())

    def relative_raw():
        return dg.fp8_fp4_mqa_logits_topk(*args, 512)

    def relative_model():
        ids = relative_raw()
        invalid = ids == torch.iinfo(torch.int32).max
        ids.add_(starts[:, None])
        return ids.masked_fill_(invalid, -1)

    def global_model():
        return dg.fp8_fp4_mqa_logits_topk(*args, 512, return_global_indices=True)

    assert dg._C.mqa_topk_global_indices_preserves_selection
    torch.testing.assert_close(global_model(), relative_model(), rtol=0, atol=0)
    scores = logits()
    expected_ids = select(scores)
    sample = torch.linspace(0, rows - 1, 17, device='npu').long()
    expected = scores[sample].gather(1, (expected_ids[sample] - offset).long()).sort(1).values.cpu()
    for name, call in [('relative', relative_model), ('global', global_model)]:
        ids = call()
        assert ((ids >= offset) & (ids < (starts + lengths)[:, None])).all()
        assert (ids[:, 1:] > ids[:, :-1]).all()
        selected = scores[sample].gather(1, (ids[sample] - offset).long()).sort(1).values.cpu()
        torch.testing.assert_close(selected, expected, rtol=0, atol=0)

    calls = [('mqa_only', logits), ('topk_only', lambda: select(scores)),
             ('unfused_model', unfused), ('relative_raw', relative_raw),
             ('relative_model', relative_model), ('global_model', global_model)]
    for _ in range(3):
        for _, call in calls:
            call()
    torch.npu.synchronize()

    def measure(call):
        begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        begin.record()
        for _ in range(iterations):
            call()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end) * 1000 / iterations

    timings = {name: [] for name, _ in calls}
    for r in range(rounds):
        order = calls[r % len(calls):] + calls[:r % len(calls)]
        if r % 2:
            order = list(reversed(order))
        for name, call in order:
            timings[name].append(measure(call))
    med = {name: median(values) for name, values in timings.items()}
    print('RESULT', json.dumps(dict(s1=rows, s2=bound, mode=mode, dtype='FP4',
        heads=32, dim=128, topk=512, scale_layout='row', start=offset,
        mean_valid_k=float(lengths.float().mean()), rounds=rounds, iterations=iterations,
        correctness='all-row range/order; 17 sampled rows exact BF16 Top512 scores',
        median_us=med, samples_us=timings,
        relative_vs_unfused_speedup=med['unfused_model']/med['relative_model'],
        global_vs_unfused_speedup=med['unfused_model']/med['global_model'],
        global_vs_relative_time_pct=100*(med['global_model']/med['relative_model']-1))), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['causal', 'full'], default='causal')
    p.add_argument('--rounds', type=int, default=7)
    p.add_argument('--iterations', type=int, default=10)
    opt = p.parse_args()
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    print('VERSIONS', torch.__version__, torch_npu.__version__, dg.__file__, deep_select.__file__, flush=True)
    for bound in (8192, 16384, 32768, 65536, 65544, 131072, 131088):
        one(bound, opt.mode, opt.rounds, opt.iterations)
    print('COMPLETE_S1_4K', flush=True)
