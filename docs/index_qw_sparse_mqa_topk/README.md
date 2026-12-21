# Index Q/W + Sparse MQA Logits + TopK

`deep_gemm.index_qw_sparse_mqa_topk` 面向 dav-3510 的非分页 MXFP4 稀疏检索。已准备好 KV 和稀疏块元数据，且下游只需要 TopK 位置时，可以合并 QW 投影、W 类型转换与稀疏打分选取。这个入口不更新 K 缓存。

```python
import torch
import deep_gemm as dg

# ks, ke 为 int32[T]，block_ids 为 int32[T, C]，kv 为 (int8[N, 64], int16[N, 2])
block_size = 8
metadata = dg.get_sparse_mqa_logits_metadata(
    ks, ke, kv[0].size(0), block_ids, torch.int8, block_size
)
indices = dg.index_qw_sparse_mqa_topk(
    x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
    kv, metadata, block_ids.size(1), block_size, 512,
    softmax_scale=scale,
)
```

- 前八个张量与 `indexer_prologue_qw` 一致。加载权重时把 wqb 和 ww 转成 FRACTAL_NZ。只支持 32 个头、头维 128 和有限的缩放值。
- 块宽 8 或 16。块编号和元数据须匹配当前输入、容量和 AI Core 数。有效块严格递增。算子不回读设备端块表来校验内容。
- 返回 `int32[T,topk]` 压缩位置，按位置递增。同分优先小列，空位填 `INT_MAX`。结果行跨度向上对齐至 8。所有候选都能保留时，直接从元数据生成位置。
- 在 DeepInfer 的非分页 Prefill 候选消费层接入时，需保留 KV 准备、元数据生成、无效位转成 `-1` 和 `restore_candidate_indices_inplace`。候选源层还要输出块编号，分页 Decode 使用另一条路径。当前变更仅提供 DeepGemm 算子。

## 复现

在具备仓库编译依赖的 950DT 环境中从仓库根目录执行。使用新目录可以隔离扩展对象、JIT 缓存和原始 profiling 文件。

```bash
out=$(mktemp -d)
export DG_JIT_CACHE_DIR="$out/jit"
python3 setup.py build_ext --inplace --force --build-temp "$out/obj"
export PYTHONPATH="$PWD:$PWD/tests:$PYTHONPATH"
python3 -m pytest -q tests/test_index_qw_sparse_mqa_topk.py
python3 tests/bench_index_qw_sparse_mqa_topk.py --device 0 --out "$out/perf"
```

[数学与接口](index_qw_sparse_mqa_topk_definition.md) · [实现设计](index_qw_sparse_mqa_topk_design.md) · [板测与限制](verification_950dt.md)
