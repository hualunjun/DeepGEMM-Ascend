import torch


def tf32_hc_prenorm_gemm(a: torch.Tensor, b: torch.Tensor, d: torch.Tensor,
                         sqr_sum: torch.Tensor, num_splits: int | None = None) -> None:
    """Write split-K hyperconnection prenorm products and square sums using TileLang."""
    from .hc_prenorm import tf32_hc_prenorm_gemm as run
    return run(a, b, d, sqr_sum, num_splits)
