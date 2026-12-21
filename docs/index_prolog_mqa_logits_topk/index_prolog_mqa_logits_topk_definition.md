# index_prolog_mqa_logits_topk

依次执行 [index_prolog](../index_prolog/README.md) 与 `fp8_fp4_mqa_logits_topk`。保留前者的 15 个输入张量、softmax_scale、eps、is_neox，保持投影、RoPE、RMSNorm、量化和写缓存的语义。T 为查询数（1 到 262144），S 为更新数，允许 S=0。有效槽对应的 positions 必须在表内，重复槽保留最后一次写入，无效槽跳过。eps 有限正，输入和投影中间值有限，分数无 NaN。

## 非分页 KV

默认直接读取本次更新后的单个连续物理页 uint8[1,N,1,68]，起点至少 2 字节对齐。前 64N 字节为 MXFP4 数据，随后 4N 字节为 UE8M0 比例因子。也可传入已经收集好的独立 `kv=(data,sf)`，此时缓存仍按原规则更新，算分读取传入的历史，允许更新多页缓存。data 是连续 int8[N,64]，sf 是 int16[N,2]，支持行连续或转置连续的列主序。N 在 [1,INT_MAX] 内。调用方需初始化所有有效范围的历史 KV 和比例因子。

## 行范围与输出

新增关键字参数 cu_seq_len_k_start、cu_seq_len_k_end 是连续 int32[T]。调用方保证 0≤start≤end≤N，且 end-start≤max_seqlen_k，max_seqlen_k 是正 int32。范围为左闭右开，允许空行、非对齐起点和不同的行宽。topk 为 1 到 4096。张量均在同一设备，缓存和候选输出各自使用独立存储。

返回 (token_ids, index_k_cache)。缓存原地更新。token_ids 是 int32[T,topk] 的行内相对位置，按位置升序，未填满处为 2147483647。普通路径同分优先早出现的位置。带候选块且行长超过 4096 时沿用原算子 DeepSelect 的页优先级规则。可选的 candidate_blocks 是连续 int32[T,Kb] 输出，Kb 是 8 的倍数且 8≤Kb≤4096。要求 topk=512，candidate_block_size 为 8 或 16，max_seqlen_k 不超过 32768 个块。以 start 为块起点，按块内最大 BF16 分数选块，普通块分数上限为 BF16 最大有限值，最后一个非空块强制入选，按相对块号升序填充，空位为 -1。块数超过 2048×warmup 时块同分也使用页优先级。Kb≤512 时 warmup=2，512<Kb≤1024 时为 3，更大时为 4。无候选输出时 candidate_block_size=0。

## 普通路径 CPU 参考伪代码

```python
Q, SF, W, cache = index_prolog_ref(inputs, cache)
keys = dequant(kv if kv is not None else unpack_page(cache))
for i in range(T):
    scores = []
    for j in range(start[i], end[i]):
        acc = bf16(0)
        for h in range(32):
            dot = dot_fp32(dequant(Q[i, h], SF[i, h]), keys[j])
            acc = bf16_mula(acc, bf16(relu(dot)), bf16_rne(W[i, h]))
        scores.append(acc)
    chosen = sorted(stable_argsort_desc(scores)[:topk])
    token_ids[i] = chosen + [2147483647] * (topk - len(chosen))
```

32 头、每头 128 维。FP32 权重乘缩放系数后按最近偶数舍入为 BF16，点积结果经 ReLU 后转 BF16，并逐头做 BF16 乘加。临界分数可能受舍入影响，逐位验收以同机串联调用为准。
