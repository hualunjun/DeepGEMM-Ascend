"""EP8 BF16 lookup reduction split, including ragged and masked routes."""
import os

import torch
import torch_npu
import torch.distributed as dist
import deep_gemm as dg

from test_m2_bf16_ep8 import D, H, K, E, EP, LOCAL, MMA, inputs, matrix


@torch.no_grad()
def run():
    rank = dist.get_rank()
    down, up = matrix(D, H, D, 7300), matrix(H, D, H, 7301).t().contiguous()
    shared = matrix(2 * D, D, D, 7302), matrix(D, D, D, 7303)
    raw = tuple(torch.stack([matrix(n, H, H, 8000 + 2 * e + layer)
                             for e in range(rank * LOCAL, (rank + 1) * LOCAL)])
                for layer, n in enumerate((2 * H, H)))
    rw = dg.transform_weights_for_mega_moe(*raw, activation="situglu", mma_type=MMA)
    sw = dg.transform_weights_for_mega_moe(*shared, activation="situglu", mma_type=MMA)
    buf = dg.SymmBuffer(dist.group.WORLD, E, 32768, K, H, H, 1, mma_type=MMA, m2_projected=True)
    try:
        for case, m, beta in [
            ("lower", 3840, None), ("ragged", 3841 + rank, None),
            ("upper", 8192 - rank, None), ("outside", 8193, None),
            ("custom_beta", 4096 + rank, (7., 10.)),
        ]:
            x, ids, gates = inputs(rank, m)
            def evaluate(share):
                return dg.m2_mega_moe(
                    x, ids, gates, down, up, *rw, *sw, buf, low_latency=False,
                    fused_input_prepare=True, bf16_situglu="lookup",
                    bf16_aiv0_share=share, situglu_betas=beta)
            baseline = evaluate(0.)
            for share in (.25, .5):
                out = evaluate(share)
                mismatches = (out != baseline).sum().to(torch.int64)
                dist.all_reduce(mismatches)
                assert mismatches.item() == 0, (case, share, mismatches.item())
            if rank == 0:
                print(case, "passed", flush=True)
        torch.npu.synchronize()
        dist.barrier()
    finally:
        buf.destroy()


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    try:
        assert dist.get_world_size() == EP
        ready = torch.ones(1, device="npu")
        dist.all_reduce(ready)
        assert ready.item() == EP
        run()
    finally:
        dist.destroy_process_group()
