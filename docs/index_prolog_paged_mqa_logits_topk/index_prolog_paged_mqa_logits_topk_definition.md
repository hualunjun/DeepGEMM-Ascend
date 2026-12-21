# index_prolog_paged_mqa_logits_topk

面向 Ascend 950，语义按顺序等价于 `index_prolog` 后接 `fp8_fp4_paged_mqa_logits_topk`。保留前者的 15 个输入和 softmax_scale、eps、is_neox 参数。返回 (token_ids, index_k_cache)，缓存原地写入，Q、比例因子和 W 为内部临时量。

T 为查询数，1 至 262144。S 为独立的 K 更新数，可以为零。保持 index_prolog [原有输入限制](../index_prolog/README.md)、RoPE、RMSNorm、量化和无效槽跳过、重复槽最后一条生效的规则。缓存是 uint8[P,B,1,68]，P 至少为 1，B 为 64 或 128。每页先存 B×64 字节 MXFP4 数据，再存 B×4 字节比例因子，允许页间填充，起点和页跨度按 4 字节对齐。仅支持逻辑页格式。

额外关键字参数如下，张量均在同一设备。除了原地返回的缓存，缓存和候选块输出不得与任何其他参数共享存储。有效槽对应的 positions 必须在三角函数表内，eps 有限正，输入及投影中间值有限。

- context_lens 为连续 int32[T,1]，各行长度 L 在 [0,max_context_len] 内，max_context_len 为非负 int32。
- block_table 为 int32[T,C]，行跨度可用 uint32 表示、末轴连续，C 至少为 ceil(max_context_len/B)。位置 j 读取物理页 block_table[i,j//B] 的第 j%B 行。调用方保证有效页号在 [0,P)，并已初始化被读的历史。
- indices 为连续 int32[T]，连续相等的请求号必须共享相同的逻辑页映射。调度器从分组首行读页号，每行都需覆盖该组最大有效长度，即使本行长度为零。各行按各自长度截断，零长度行填满哨兵。schedule_meta 可省略，传入时为 get_paged_mqa_logits_metadata 生成的连续 int32[核数+1,2]，整行 TopK 调度无需读取该张量。
- topk 为 1 至 4096。仅支持 sorted_index=True，use_ascend_kv_layout=False。
- 可选 candidate_blocks 为连续 int32[T,Kb] 输出，Kb 为 8 的倍数且在 [8,4096]，此时 topk=512，candidate_block_size 为 8 或 16，最大长度不超过 32768 个块。按块内最大分数选块，普通块分数上限为 BF16 最大有限值，强制保留最后有效块，逻辑块号升序，空位填 -1。省略时 candidate_block_size=0。

对第 i 个查询和 0≤j<L，计算 32 个头各自的 128 维 Q 和更新后 K 的点积，分别做 ReLU 后乘对应 BF16 权重，再沿头求和。权重为 index_prolog 的 FP32 W 按最近偶数舍入为 BF16。点积、归约与最终 BF16 分数的舍入沿用分页 MQA，实现要求分数无 NaN。选最大 min(L,topk) 个分数，普通路径边界同分优先较小的 j。候选块模式 L>4096 时沿用原核的 DeepSelect 页优先级处理临界同分。token_ids 为 int32[T,topk]，按逻辑位置升序，空位填 2147483647。即使全部入选仍必须执行 K 更新。

## 普通路径 CPU 参考伪代码

```python
Q, SF, W, cache = index_prolog_ref(inputs, cache)
w = bf16_rne(W)
for i in range(T):
    scores = []
    for j in range(context_lens[i, 0]):
        key = dequant(cache, block_table[i, j // B], j % B)
        acc = bf16(0)
        for h in range(32):
            dot = dot_fp32(dequant(Q[i,h], SF[i,h]), key)
            acc = bf16_mula(acc, bf16(relu(dot)), w[i,h])
        scores.append(acc)
    selected = sorted(stable_argsort_desc(scores)[:topk])
    token_ids[i] = selected + [2147483647] * (topk - len(selected))
```

逐头 BF16 乘加的舍入可能影响边界名次，最终逐位对比以同机串联算子为准。
