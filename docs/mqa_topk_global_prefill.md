# Prefill MQA TopK global indices (qli-1226)

## Source and scope

`qli-1226` starts at hualunjun/qli-qqy-fused (`1efe32b`).
`qli-1226-comment` starts at hualunjun/qli-qqy-fused-comment (`0b19b62`).
Both already contain liuaimu/main (`efcaecf`); merging that main is a no-op.
The comment branch retains its original Golden/documentation additions.

Dense logits and fused TopK keep their separate API, JIT, device implementation
and dense scheduler files. This change does not edit the unfused implementation
or replace hualunjun's fused kernel with liuaimu's combined implementation.
Common platform utilities and existing paged scheduling remain shared as in the
source branch. The mathematical score computation and selection algorithms are unchanged.

## Operator contract

The independent fused API now accepts `return_global_indices=True` for a per-row
bound up to 131088 and advertises
`deep_gemm._C.mqa_topk_global_indices_max_seqlen_k = 131088`.
MXFP4, H32, D128, Top512 and packed-K INT32 restrictions remain in place.
The writeback-only mode advertises
`deep_gemm._C.mqa_topk_global_indices_preserves_selection = True`.
Token-only calls use the original dense kernel, with the same scale layout,
scheduling, selection and tie handling as relative output. Candidate calls retain
their original candidate kernel and capacity selection. The output flag changes
neither dispatch nor capacity; it only changes token writeback.

For valid selected positions, the final writeback adds the row's `ks`.
Padding is written as -1. Candidate blocks remain sequence-local and use -1
padding. The bound is per row, not the total packed KV allocation.

Default output stays relative with INT_MAX padding. The three Python operations
Equal / Add / MaskedFill adapt that default output to the model's global/-1
contract; they are not additional attention arithmetic.

## Model integration

In DeepInfer's `MQA._topk_prefill`, inside the existing fused dense branch,
replace the global-mode capability/shape decision with:

```python
ext = getattr(deep_gemm, "_C", None)
supports_global_ids = getattr(ext, "mqa_topk_supports_global_indices", False)
preserves_selection = getattr(ext, "mqa_topk_global_indices_preserves_selection", False)
global_limit = getattr(ext, "mqa_topk_global_indices_max_seqlen_k", 131072)
global_ids = (
    supports_global_ids
    and preserves_selection
    and envs.DEEPINFER_FUSE_MQA_GLOBAL_INDICES
    and q_fp8or4.dtype == torch.int8
    and (self.n_head, self.head_dim, self.topk_tokens) == (32, 128, 512)
    and self.max_kv_len in (65536, 65544, 131072, 131088)
    and self.max_kv_len <= global_limit
)
if supports_global_ids:
    kwargs["return_global_indices"] = global_ids

# Existing fused call, with q/kv/weights/ks/ke and optional candidate outputs:
# indices = deep_gemm.fp8_fp4_mqa_logits_topk(..., **kwargs)
return indices if global_ids else _finish_fused_topk(indices, ks)
```

Do not delete the fallback, add `ks` twice, or reinterpret candidate blocks as
absolute indices. Keep Decode page conversion, sparse candidate restoration and
the separate SWA workspace offset in `kv_index_cat`.

For max_model_len=131072, NextN=5 and zero-overhead scheduling reserve 16 extra
positions. The runtime bound is 131088, so C2 needs 65544 and C1 needs 131088.
Do not reduce model context or truncate the API bound to bypass validation.

Deploy matching compiled bindings and JIT headers, restart workers and set:

```ini
PREFILL_MAX_MODEL_LEN=131072
DEEPINFER_FUSE_MQA_TOPK=1
DEEPINFER_FUSE_MQA_CANDIDATE_TOPK=1
DEEPINFER_FUSE_MQA_GLOBAL_INDICES=1
```

This repository change alone does not deploy a DeepInfer model change. Verify
the loaded extension path/capabilities and actual call arguments in the worker.
The GitHub Ascend-Cloud-CI checkout was unavailable with the local credentials;
the integration above follows the two user-supplied documents, not a claim of
having modified or verified its latest master.

## Precision and validation

Use `01-MQA-TopK.zip`'s `tools/dense_mqa_topk/npu_golden.py` unchanged, SHA-256
`1bf5bc4923f9c70a999cade9eb3c07120971909342644dd0df5543c580de03b6`.
It references unfused NPU logits plus DeepSelect and checks exact selected BF16
score multisets, order, uniqueness, padding and required final candidate block.

Run its row/MN scale-layout grid for the unchanged relative modes. Add
`tests/check_mqa_global_golden.py` with that Golden module on PYTHONPATH for
65536, 65544, 131072, 131073 and 131088, >64K starts, empty and short rows,
flat ties, both candidate block sizes, and compact query counts 135/268/269.
`tests/test_dense_qli_bounds.py` also checks rejection of 131089.

The writeback-only implementation preserves the original relative-mode token
selection exactly after applying the offset/padding conversion. Candidate block
indices are unchanged. This is a regression property of the change, not a
requirement to reproduce DeepSelect tied indices. Acceptance against DeepSelect
continues to require exact selected Top512 BF16 score multisets, not tied indices.
The global Golden checks both properties, including empty/short and flat rows.

`tests/bench_mqa_global_indices.py` compares relative fused plus all three
postprocessing operations against writeback-only output on the same inputs.
`tests/bench_mqa_s1_4k.py` additionally measures unfused MQA + DeepSelect at
S1=4096, with causal/full lengths, and asserts output equality with relative
fusion plus postprocessing before timing.

## Recorded device results

Historical results under `validation/qli-1226/209-s1-4k` measured the inherited
DeepSelect-aligned global path; they do not measure this writeback-only revision.
This revision follows the user's subsequent instruction to fuse only output
postprocessing into the original kernel. See the latest validation README for
new device results; do not mix old global-path timings with this implementation.
