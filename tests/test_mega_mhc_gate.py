"""Compare fused mHC routing with the two original kernels on identical inputs."""

import argparse
import statistics
import time

import torch
import torch_npu  # noqa: F401

import deep_gemm
from test_mega_mhc import assert_bitwise_equal, make_inputs, make_outputs


def make_case(m, hidden, experts, topk, mode, layout, image_routing=True):
    inputs, _ = make_inputs(m, hidden, 2026)
    torch.manual_seed(731)
    device = inputs["x"].device
    reference = make_outputs(inputs, layout, mode)
    actual = make_outputs(inputs, layout, mode)
    # Standalone routing always needs an externally visible BF16 activation.
    if reference["y_bf16"] is None:
        reference["y_bf16"] = torch.empty_like(inputs["x"])
    weight = torch.randn(experts, hidden, device=device, dtype=torch.bfloat16) / hidden**0.5
    gate = dict(num_topk=topk, use_shared_as_routed=False, num_shared_experts=0,
                routed_scaling_factor=1.5, ep_rank=0, bias=torch.randn(experts, device=device) * 0.01)
    if image_routing:
        gate.update(image_bias=-gate["bias"], image_token_mask=torch.arange(m, device=device) % 2 == 0)

    def routing_buffers():
        return (torch.empty((m, topk), device=device, dtype=torch.int64),
                torch.empty((m, topk), device=device, dtype=torch.float32))

    ref_route, fused_route = routing_buffers(), routing_buffers()

    def baseline():
        deep_gemm.mega_mhc(**inputs, **reference)
        deep_gemm.bf16_mega_gate(reference["y_bf16"], weight, **gate, out=ref_route)

    def fused():
        return deep_gemm.mega_mhc_gate(**inputs, **actual, gate_weight=weight, **gate, out=fused_route)

    def check():
        assert_bitwise_equal(actual, reference, (m, hidden, mode, layout))
        torch.testing.assert_close(fused_route[0], ref_route[0], rtol=0, atol=0)
        torch.testing.assert_close(fused_route[1], ref_route[1], rtol=2e-6, atol=2e-7)

    return baseline, fused, check


def test_mega_mhc_gate():
    for m, mode, layout in [(0, "bf16", "row"), (1, "bf16", "row"), (65, "fp8", "col"),
                            (80, "both", "row"), (96, "bf16", "row"), (1025, "both", "col")]:
        baseline, fused, check = make_case(m, 5120, 128, 3, mode, layout, image_routing=m != 1)
        baseline()
        fused()
        torch.npu.synchronize()
        check()


def profile_device(baseline, fused, repetitions, rounds):
    from deep_gemm.testing import bench_msprof

    samples = {"mega_mhc_kernel": [], "mega_gate_impl": [], "GateStage": []}
    arms = [(baseline, ["mega_mhc_kernel", "mega_gate_impl"]), (fused, ["GateStage"])]
    for i in range(rounds):
        for op, names in (arms if i % 2 == 0 else reversed(arms)):
            profiles = bench_msprof(op, kernel_names=names, num_warmups=3, num_tests=repetitions,
                                    flush_l2=False, backend="fast")
            for name, profile in zip(names, profiles):
                if profile is None:
                    raise RuntimeError(f"NPU profiler did not capture {name}")
                samples[name].append(profile.dur_us)
    return tuple(statistics.median(samples[name]) for name in ("mega_mhc_kernel", "mega_gate_impl", "GateStage"))


def benchmark(m, hidden, experts, topk, mode, repetitions, rounds, execution="device"):
    baseline, fused, check = make_case(m, hidden, experts, topk, mode, "row")
    baseline()
    fused()
    torch.npu.synchronize()
    check()
    if execution == "device":
        mhc_us, gate_us, fused_us = profile_device(baseline, fused, repetitions, rounds)
        check()
        baseline_us = mhc_us + gate_us
        print(f"device M={m} H={hidden} E={experts} topk={topk} output={mode}  "
              f"MegaMHC={mhc_us:.3f} us  MegaGate={gate_us:.3f} us  baseline={baseline_us:.3f} us  "
              f"fused={fused_us:.3f} us  speedup={baseline_us/fused_us:.3f}x", flush=True)
        return baseline_us / fused_us

    def graph_timer(op):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(repetitions):
                op()

        def measure():
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1000 / repetitions
        return measure

    def eager_timer(op):
        def measure():
            start = time.perf_counter()
            for _ in range(repetitions):
                op()
            torch.npu.synchronize()
            return (time.perf_counter() - start) * 1e6 / repetitions
        return measure

    timer = graph_timer if execution == "graph" else eager_timer
    measure = [timer(baseline), timer(fused)]
    for _ in range(3):
        for fn in measure:
            fn()
    samples = [[], []]
    for i in range(rounds):
        for index in ((0, 1) if i % 2 == 0 else (1, 0)):
            samples[index].append(measure[index]())
    check()
    old, new = map(statistics.median, samples)
    print(f"{execution} M={m} H={hidden} E={experts} topk={topk} output={mode}  "
          f"baseline={old:.3f} us  fused={new:.3f} us  speedup={old/new:.3f}x", flush=True)
    return old / new


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--experts", type=int, default=384)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--mode", choices=("bf16", "both", "fp8"), default="bf16")
    parser.add_argument("--repetitions", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--execution", choices=("device", "graph", "eager"), default="device")
    parser.add_argument("--min-speedup", type=float)
    args = parser.parse_args()
    if args.repetitions < 1 or args.rounds < 1 or args.tokens < 1:
        parser.error("tokens, repetitions and rounds must be positive")
    speedup = benchmark(args.tokens, args.hidden, args.experts, args.topk, args.mode,
                        args.repetitions, args.rounds, args.execution)
    if args.min_speedup and speedup < args.min_speedup:
        raise SystemExit(f"Measured {speedup:.3f}x, below the requested {args.min_speedup:.3f}x")
