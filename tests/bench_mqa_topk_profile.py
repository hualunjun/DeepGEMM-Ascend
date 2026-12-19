"""Compare fused MQA kernels using msprof. See docs/mqa_topk_prefill.md."""
import argparse
import csv
import hashlib
import importlib.util
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile


def isolate_token_path(tmp):
    """Disable block output and reduction in a throwaway JIT include tree."""
    package = Path(importlib.util.find_spec("deep_gemm").origin).parent
    dst = Path(tmp) / "deep_gemm"
    shutil.copytree(package, dst, ignore=shutil.ignore_patterns("__pycache__"))
    header = dst / "include/deep_gemm/mqa_logits.hpp"
    text = header.read_text()
    for call in ("mqa_candidates::append<kCandidateBlock>", "mqa_topk::finish_row<true, true>"):
        # Keep the dual-output launch, token page order, UB layout, and tail scheduling.
        text, count = re.subn(re.escape(call) + r"\(\s*row(?:->keys)?,[^;]+\);", "(void)row;", text)
        if count != 1:
            raise RuntimeError(f"Unexpected candidate code for {call}: {count} matches")
    if "kCachedCandidates" in text:
        # Small shapes bypass the reduction. Only direct block numbering and its DMA remain.
        for call in ("mqa_topk::pack_row<false, true>(nullptr, nullptr,",
                     "asc_copy_ub2gm_align(candidates + first * block_topk,"):
            text, count = re.subn(re.escape(call) + r"[^;]+\);", "(void)0;", text)
            if count != 1:
                raise RuntimeError(f"Unexpected cached candidate code for {call}: {count} matches")
    header.write_text(text)
    sys.path.insert(0, str(dst.parent))


def cases(grid, ablate):
    if grid:
        for q in (1024, 2048, 4096, 8192):
            for k in (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072):
                ends = [max(0, k-q+i) for i in range(q)]
                ends[-1] = k
                yield "single", 1, k, k, [0]*q, ends

    # The 64-step window starts with 1024 remaining rows of the first request.
    # Other requests contribute at most 2816 rows on top of 97536 shared tokens.
    for i in range(11):
        first = (1024 - 4096*i - 1) % 2816 + 1
        remain = 4096-first
        parts = [first] + [2816]*(remain//2816)
        if remain % 2816:
            parts.append(remain % 2816)
        for kind, ratio in (("dense", 2), ("source", 1)):
            if kind == "dense" and ablate:
                continue
            starts, ends = [], []
            base = 0
            for j, count in enumerate(parts):
                stop = 97536 + count if j == len(parts)-1 else 100352
                begin = stop-count
                if kind == "source":
                    begin = max(begin, min(stop-1, 100352-134))
                for pos in range(begin, stop):
                    starts.append(base)
                    ends.append(base+(pos+1)//ratio)
                base += stop//ratio
            yield kind, 6 if i < 9 else 5, base, 131072//ratio, starts, ends


def run(args):
    import torch
    import deep_gemm as dg
    from deep_gemm.testing.bench import bench_msprof
    from test_mqa_logits_topk import make_case

    torch.npu.set_device(0)
    global_cap = getattr(dg._C, "mqa_topk_supports_global_indices", False)
    print(torch.npu.get_device_name(0), dg.get_num_sms(), "global indices:", global_cap, flush=True)
    with open(args.output, "x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "q", "packed_k", "steps", "mode", "global_ids", "token_sha256",
                         "block_sha256", "median_us", "run_us"])
        for kind, steps, k, bound, starts, ends in cases(not args.packed_only, args.ablate):
            rows = len(starts)
            torch.manual_seed(47)
            q, kv, w = make_case(rows, k, 32, 128, 512, fp4=True)[0][:3]
            ks, ke = (torch.tensor(x, device="npu", dtype=torch.int32) for x in (starts, ends))
            if kind != "single":
                q = q[0], q[1].contiguous().view(rows, 32, 2)
                kv = kv[0], kv[1].contiguous()
            kwargs = {}
            if global_cap and kind != "single":
                kwargs["return_global_indices"] = True
            blocks = torch.full((rows, 2048), -77, dtype=torch.int32, device="npu")
            modes = ["ablated"] if args.ablate else (["token"] if kind == "dense" else ["dual"])
            if not args.ablate and kind == "single" and rows == 4096:
                modes.append("token")
            for mode in modes:
                options = kwargs.copy()
                if mode != "token":
                    options.update(candidate_blocks=blocks, candidate_block_size=8)
                kernel = "mqa_candidate_topk_impl" if options else "mqa_logits_impl"

                def call():
                    return dg.fp8_fp4_mqa_logits_topk(q, kv, w, ks, ke, bound, 512, **options)

                result = call().cpu()
                if kind != "single" and not global_cap:
                    result = torch.where(result == 2147483647, -1, result + ks.cpu()[:, None])
                token_hash = hashlib.sha256(result.numpy()).hexdigest()
                block_hash = ""
                if mode == "ablated":
                    assert (blocks.cpu() == -77).all(), "ablation still writes blocks"
                if mode == "dual":
                    assert (blocks.cpu() >= -1).all()
                    block_hash = hashlib.sha256(blocks.cpu().numpy()).hexdigest()
                times = []
                for _ in range(args.rounds):
                    p = bench_msprof(call, kernel_names=kernel, num_warmups=4,
                                     num_tests=args.repeat, flush_l2=False)
                    times.append(round(p.dur_ns/1000, 5))
                duration = round(statistics.median(times), 5)
                writer.writerow([kind, rows, k, steps, mode, int(bool(kwargs)), token_hash,
                                 block_hash, duration, " ".join(map(str, times))])
                f.flush()
                print(kind, rows, k, mode, duration, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ablate", action="store_true", help="profile the same tiling without block operations")
    parser.add_argument("--packed-only", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    args = parser.parse_args()
    if min(args.rounds, args.repeat) < 1:
        parser.error("rounds and repeat must be positive")
    if args.ablate:
        with tempfile.TemporaryDirectory() as tmp:
            isolate_token_path(tmp)
            run(args)
    else:
        run(args)
