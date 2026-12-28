# qli-1226 device validation

## Current revision: writeback-only postprocessing (2026-12-28)

At the user's subsequent request, `return_global_indices=True` now preserves
hualunjun's original relative-mode kernel dispatch and selection. Only token
writeback converts valid positions to global IDs and INT_MAX padding to -1.
The capability `mqa_topk_global_indices_preserves_selection` distinguishes this
revision from the inherited DeepSelect-aligned global path. Unfused files remain
unchanged. Candidate block outputs remain unchanged.

The sections below record the previous revision and its measurements; they are
not performance evidence for the new writeback-only revision. Fresh precision
and paired performance results are archived separately under
[209-writeback-only](209-writeback-only/REPORT.md). Both cards completed without
conflict, with passing accuracy checks and consistent performance results.

## Previously accepted implementation (historical)

Base: hualunjun/qli-qqy-fused `1efe32b`; liuaimu/main `efcaecf` is already an ancestor. Only the independent fused host API limit/capability/docs change. Fused JIT, device scoring, selection and writeback algorithms remain unchanged. Accuracy means exact equality of selected Top512 BF16 score multisets; tied indices need not equal DeepSelect or the relative-mode baseline.

## 209 / 2026-12-26

Physical NPU 4, one visible logical device. Image `sha256:28719fcd926fca2a11bbccea503e5bbda1a416d83b66693f3581f38ce255368f`; torch 2.13.0+cpu / torch_npu 2.13.0. Used the user-supplied 01-MQA-TopK.zip minimal Attention binding and unchanged NPU Golden. Source-version assertions, output CSV and raw round timings are under `209-original-selection/`.

- Original relative-mode grid: 90 row-layout cases + 90 MN-layout cases; each checks token-only and token+candidate outputs (360 mode checks).
- Global output: 45 mode checks, covering padded bounds 65544/131088, 131073, >64K nonzero starts, empty/short rows, ties, block sizes 8/16, and query counts 7/135/268/269. All passed exact selected BF16 scores, bounds, padding, ordering, uniqueness and required-last-block checks.
- Eight global boundary cases passed; the following 131089 rejection assertion returned normally in the same successful run.
- Both scale layouts and FP4/FP8 relative regressions passed. Global-mode scope remains FP4 H32 D128 K512.

The binding was rebuilt from source into an isolated package. This validates the Attention subset, not a full DeepGEMM wheel build. An earlier full-package attempt in the existing user container failed because its CANN installation lacks `aclnnop/aclnn_gemm_syrk.h`; the supplied minimal-binding procedure avoids that unrelated GEMM dependency.

## Same-input paired timings

NPU event times include each complete call chain, 3 warmups, 7 alternating rounds, 10 calls per round; medians in microseconds. Input generation and first JIT compilation are outside timing. These measurements compare relative fused MQA + Equal/Add/MaskedFill against direct global fused MQA, not against unfused MQA + DeepSelect.

| Q | Per-row bound | Candidate block size | Relative + postprocess (us) | Global (us) | Global time increase |
|---:|---:|---:|---:|---:|---:|
| 135 | 131088 | 8 | 296.248 | 327.949 | 10.70% |
| 269 | 131088 | 8 | 484.403 | 540.729 | 11.63% |
| 4096 | 65544 | 0 | 2914.605 | 3078.835 | 5.63% |

The three postprocessing calls are absent from the global benchmark function, but the inherited global mode selects a different kernel/tie-order path and is slower for these inputs. This is a measured regression, not a claimed optimization. Do not extrapolate the document’s historical 76 us/step to a positive end-to-end gain. No model TPS run was performed.

## Reproduction notes

Golden SHA-256: `1bf5bc4923f9c70a999cade9eb3c07120971909342644dd0df5543c580de03b6`. Select `tools/dense_mqa_topk/npu_golden.py` and the archive’s `run/docker.sh`, `run/on_host.sh`, `run/build_minimal.sh`. Use the changed checkout, a fresh output directory and fresh JIT cache. Preserve the archive’s original source manifest separately and record hashes of the changed source.

In the temporary harness copy only, rename the copied `profile.py` to `qli_profile.py` to avoid shadowing Python’s standard-library `profile`, and update its invocation. Keep the container after completion (no `--rm`). No global Python/CANN installation, system configuration, other users’ processes or containers was changed.

A later selection-preserving kernel experiment was abandoned at the user’s instruction. Its results are not acceptance evidence for this branch. All numbers above come from the original-selection implementation.

## Final-source rerun / 209 cards 3 and 4 / 2026-12-28

| Device | Source commit tested | Relative mode checks | Global mode checks | Boundary cases |
|---|---|---:|---:|---:|
| 3 | qli-1226 `4523893` | 360 | 54 | 8 + rejection of 131089 |
| 4 | qli-1226-comment `d5b4511` | 360 | 54 | 8 + rejection of 131089 |

Both runs passed. The expanded global suite also covers all-flat 512/8192/16384
bounds at 4 × core-count queries. Each archived source manifest has been checked
against the final checkout; all tracked source hashes match. No fused device
or JIT implementation changes were adopted.

The cards were idle at launch, but other model processes started on both cards
while the tests were running. The occupancy monitor marked `conflict`; those
runs are valid observations of passed numeric assertions but their timings are
excluded from performance conclusions. Only this task's two containers were
stopped; they and all logs were retained. No other process/container was stopped.

Raw precision records are under `209-final/card3-qli-1226` and
`209-final/card4-qli-1226-comment`. The subsequent isolated performance reruns
completed on both cards without conflict; their records are under
`209-s1-4k/card3-global-perf` and `209-s1-4k/card4-global-perf`.

Additional S1=4096 comparisons against unfused MQA + DeepSelect completed for
causal inputs on both cards and full-length inputs on card 4, without conflict.
See [performance report](209-s1-4k/REPORT.md), raw logs and summary_us.csv.
No production kernel implementation was changed for these measurements.
