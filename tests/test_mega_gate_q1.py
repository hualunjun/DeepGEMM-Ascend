"""Mega Gate tests for softmax-routed gating (IQuest-Q1 style).

Q1 routes with ``softmax(logits) -> top-k -> renormalize``. The global softmax
denominator cancels in the renormalization, so this is the same as
``top-k by logit -> softmax over the selected experts``, which Mega Gate exposes as
``scoring_func="softmax"`` (and as the ``bf16_q1_moe_gate`` convenience wrapper).

The checks below compare against ``aclnn_bf16_gemm_nt`` fp32 logits, so they also
verify that the fused kernel keeps the routing math in fp32 end to end.
"""

import torch

import deep_gemm
from deep_gemm.testing import bench_msprof
from deep_gemm.testing.disable_fallback import disable_cpu_fallback

NUM_EXPERTS = 256
HIDDEN = 3072
TOPK = 8


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    # Match upstream's FP64 metric; Ascend does not support FP64 tensor arithmetic.
    x, y = x.cpu().double(), y.cpu().double()
    denominator = (x * x + y * y).sum()
    return 0.0 if denominator == 0 else (1 - 2 * (x * y).sum() / denominator).item()


def make_inputs(num_tokens: int, hidden: int = HIDDEN, num_experts: int = NUM_EXPERTS, seed: int | None = None):
    if seed is not None:
        torch.manual_seed(seed)
    return dict(
        x=torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device='npu'),
        weight=torch.randn((num_experts, hidden), dtype=torch.bfloat16, device='npu').mul_(hidden ** -0.5),
    )


def run_gate(inputs, topk: int = TOPK, scaling: float = 1.0):
    return deep_gemm.bf16_q1_moe_gate(inputs['x'], inputs['weight'], topk, scaling, 0)


def run_reference_gemm(inputs) -> torch.Tensor:
    logits = torch.empty(
        (inputs['x'].shape[0], inputs['weight'].shape[0]), dtype=torch.float32, device=inputs['x'].device)
    deep_gemm.aclnn_bf16_gemm_nt(inputs['x'], inputs['weight'], logits)
    return logits


def check_correctness(inputs, topk: int = TOPK, scaling: float = 1.0) -> float:
    topk_idx, topk_weights = run_gate(inputs, topk, scaling)
    logits = run_reference_gemm(inputs)
    num_tokens = logits.shape[0]

    assert topk_idx.shape == topk_weights.shape == (num_tokens, topk)
    assert (topk_idx.dtype, topk_weights.dtype) == (torch.int64, torch.float32)

    reference_idx = torch.topk(logits, topk, dim=-1).indices
    # Tied experts may be ordered differently; only the selected set has to match unless the
    # swapped experts have distinguishable logits.
    mismatched_rows = 0
    for row in range(num_tokens):
        ours, reference = set(topk_idx[row].tolist()), set(reference_idx[row].tolist())
        if ours == reference:
            continue
        swapped = list(ours - reference) + list(reference - ours)
        spread = (logits[row][swapped].max() - logits[row][swapped].min()).item()
        if spread > 1e-5:
            mismatched_rows += 1
    assert mismatched_rows == 0, f'{mismatched_rows} of {num_tokens} rows selected a different expert set'

    # The emitted weights must be the softmax of the emitted experts' logits, scaled afterwards.
    selected_logits = logits.gather(1, topk_idx)
    expected_weights = torch.softmax(selected_logits, dim=-1, dtype=torch.float32) * scaling
    weight_error = (topk_weights - expected_weights).abs().max().item()
    assert weight_error <= 1e-5, f'{weight_error=}'

    # Normalization happens before the scaling factor is applied, so the weights sum to it.
    sum_error = (topk_weights.sum(dim=1) - scaling).abs().max().item()
    assert sum_error <= 1e-5, f'{sum_error=}'

    reference_weights = torch.softmax(torch.topk(logits, topk, dim=-1).values, dim=-1, dtype=torch.float32) * scaling
    return calc_diff(topk_weights.sort(dim=1, descending=True).values, reference_weights)


@torch.no_grad()
def test_mega_gate_q1(skip_prof: bool = False) -> None:
    disable_cpu_fallback()
    print(f'Testing Mega Gate Q1 softmax routing (E={NUM_EXPERTS}, topk={TOPK}, H={HIDDEN}):')
    for num_tokens in (1, 3, 8, 128, 512, 1024, 4096, 8192):
        inputs = make_inputs(num_tokens, seed=num_tokens)
        diff = check_correctness(inputs)
        # A non-unit scaling factor must survive the normalization.
        check_correctness(inputs, scaling=2.5)

        # The generic entry point with identity scoring is the same computation.
        indices, weights = run_gate(inputs)
        identity_indices, identity_weights = deep_gemm.bf16_mega_gate(
            inputs['x'], inputs['weight'], TOPK, False, 0, 1.0, 0,
            scoring_func='identity', num_experts=NUM_EXPERTS)
        assert torch.equal(indices, identity_indices)
        assert torch.equal(weights.view(torch.int32), identity_weights.view(torch.int32))

        expected = (indices.clone(), weights.clone())
        for _ in range(5):
            again_indices, again_weights = run_gate(inputs)
            assert torch.equal(again_indices, expected[0])
            assert torch.equal(again_weights.view(torch.int32), expected[1].view(torch.int32))

        if skip_prof:
            print(f' > T={num_tokens:5}: diff {diff:.1e}', flush=True)
            continue
        prof = bench_msprof(lambda: run_gate(inputs), kernel_names='mega_gate')
        flops = 2.0 * num_tokens * NUM_EXPERTS * HIDDEN
        print(f' > T={num_tokens:5}: {prof.dur_us:6.1f} us, {prof.tflops(flops):4.0f} TFLOPS | diff {diff:.1e}',
              flush=True)

    # 'normalize' cannot express softmax scoring, it must be rejected instead of silently
    # dividing raw logits by their sum.
    inputs = make_inputs(8, seed=0)
    try:
        deep_gemm.bf16_mega_gate(inputs['x'], inputs['weight'], TOPK, False, 0, 1.0, 0,
                                 scoring_func='softmax', weight_mode='normalize')
    except Exception:
        pass
    else:
        raise AssertionError("weight_mode='normalize' must be rejected with scoring_func='softmax'")
    print()


if __name__ == '__main__':
    test_mega_gate_q1()
