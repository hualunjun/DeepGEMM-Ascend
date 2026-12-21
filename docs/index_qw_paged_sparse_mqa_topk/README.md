# Index Q/W + Paged Sparse MQA Logits + TopK

`deep_gemm.index_qw_paged_sparse_mqa_topk` 用于 dav-3510 上 32 头、头维 128 的 MXFP4 分页索引检索。调用方准备候选块、页表和 KV。常规路径在一次核发射中计算 Q/W、RoPE、MXFP4 量化和稀疏打分选取。每次都使用当前层的投影输入。

## 接口

```python
import torch
import deep_gemm as dg

# context_lens 和 request_ids 均为 int32[T]，候选块与页表分别为 int32[T,C]、int32[T,M]
block_size = 8
metadata = dg.get_paged_sparse_mqa_logits_metadata(
    context_lens, block_table, request_ids, kv_cache.shape[1],
    candidate_blocks, torch.int8, block_size,
)

def select(layer):
    return dg.index_qw_paged_sparse_mqa_topk(
        layer.x, layer.qr, layer.wqb, layer.ww, layer.descale_qr, layer.descale_wqb,
        layer.rope_sin, layer.rope_cos, kv_cache, metadata,
        candidate_blocks.shape[1], block_size, 512, softmax_scale=layer.scale,
    )

ids_first = select(first_layer)
ids_reuse = select(next_layer)
```

- 投影输入沿用 `indexer_prologue_qw`。wqb、ww 在权重加载时转 FRACTAL_NZ。W 在 FP32 缩放后转换为 BF16。
- KV 采用 `uint8[P,L,1,68]`，每页先存全部 DATA 再存全部尺度。L 为 64 或 128，块宽 B 为 8 或 16，容量 C 按 L/B 对齐，C×B≤16384。块号须在上下文范围内严格递增，同一请求的行连续且页表一致。
- FIRST 将原始页中的候选 KV 打包到 metadata。REUSE 使用同一份快照，和原分页稀疏 logits、TopK 接口互通。实际更新 KV、页表或候选块后应重新创建 metadata。复用同一对象并保证前后调用的执行顺序。
- 输出为 `int32[T,topk]` 的压缩位置，按列号递增，无效位为 INT_MAX。全选时可跳过投影和打分，FIRST 仍写快照。接入 DeepInfer 时需保留候选生成、KV 更新和压缩位置到物理槽位的还原，按下游约定处理无效位。当前接口不返回中间 Q/W。

## DeepInfer Decode 接入边界

对应 `index_attn.py` 中已有候选块的消费层。调用点需能取得投影前的 qr、x 及各层权重，确保 KV 写入已经完成。沿用 `_get_decode_metadata` 的稀疏 metadata 对象，跳过已由本算子执行的上游 Q/W 投影、量化与后续打分选取。候选源层还需输出候选块，继续使用原路径。

对齐 `_topk_decode` 时保留下列还原步骤。它们不在本次算子计时中。

```python
topk_index.masked_fill_(topk_index == torch.iinfo(torch.int32).max, -1)
restore_candidate_indices_inplace(topk_index, candidate_blocks, candidate_block_size)
convert_kv_index(
    topk_index.unsqueeze(1), compressed_block_size,
    topk_lens.unsqueeze(1), input_metadata.block_tables,
)
```

## 复现

在满足仓库依赖的 950DT 上，从根目录执行。默认对照组是原 QW、单独 Cast 和已融合的分页稀疏 TopK。

```bash
out=$(mktemp -d)
export DG_JIT_CACHE_DIR="$out/jit"
python3 setup.py build_ext --inplace --force --build-temp "$out/obj"
export PYTHONPATH="$PWD:$PWD/tests:$PYTHONPATH"
python3 -m pytest -q tests/test_index_qw_paged_sparse_mqa_topk.py tests/test_bench_index_qw_paged_sparse_mqa_topk.py
python3 tests/bench_index_qw_paged_sparse_mqa_topk.py --device 0 --out "$out/profile"
python3 tests/bench_index_qw_paged_sparse_mqa_topk.py --analyze --out "$out/profile"
```

[接口和数学定义](index_qw_paged_sparse_mqa_topk_definition.md) · [设计与同步](index_qw_paged_sparse_mqa_topk_design.md) · [Decode 96 板测](verification_950dt.md)
