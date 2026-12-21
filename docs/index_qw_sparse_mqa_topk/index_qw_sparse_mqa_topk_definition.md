# Index Q/W 与非分页稀疏 MQA TopK

`index_qw_sparse_mqa_topk(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, kv, metadata, num_max_sparse_blocks, sparse_block_kv, topk, *, softmax_scale, sorted_index=True)` 面向 Ascend 950DT。返回 int32[T, topk]，不对外返回 Q、尺度、W 和 logits。

输入前八项和 softmax_scale 沿用 indexer_prologue_qw，T 为 qr 的行数，至少 1。x 为 BF16[>=T,5120]，qr 为 MXFP8[T,1280]，wqb 为 MXFP8[4096,1280]，ww 为 BF16[32,5120]。两组权重均为 NZ。qr、wqb 的 E8M0 尺度各为每行 40 字节，sin、cos 为 FP32[T,64]。kv 是 MXFP4 int8[N,64] 和对应的 int16[N,2] 尺度对。metadata 必须由同设备的 get_sparse_mqa_logits_metadata 以相同 T、N、块大小、最大块数和 int8 数据类型产生。沿用稀疏算子的块顺序、起止范围、有效块和 padding 约定。

1. 按原投影、RoPE、MXFP4 舍入及分块缩放规则生成 Q[T,32,128]。每两元素打包为一个字节，每 32 元素配一个 E8M0 尺度。W = BF16_RNE(FP32(x[:T] @ ww.T) * softmax_scale)，先乘后舍入。
2. 对每个有效候选 j，FIX 输出 s[h] = BF16(max(0, dot(Q[t,h,:], K[j,:])))。令 a[0]=0，按 h=0..31 逐头执行 a[h+1]=mula_bf16(a[h],s[h],W[t,h])。最终 logits 为 a[32]，不能用 FP32 一次求和后再转 BF16 替代，否则接近截断点的同分和排序会变。
3. 返回分数最高的 topk 个有效候选的压缩位置，按位置递增，空行或不足 topk 时以 INT_MAX 补齐。仅支持 sorted_index=True。所有候选都能保留时复用原稀疏核的直接输出路径。范围限制与 fp8_fp4_sparse_mqa_logits_topk 相同。

T ≤ 262144，块宽 B∈{8,16}，块数上限 C 及 topk 各在 [1,4096]，C×B < 65536。metadata 生成及消费的 active core count 一致。起止界非负，前 min(C,ceil(max(0,min(end,N)-start)/B)) 个块号严格递增，块首 i×B+start%B 在有效区间内。有效 logits 无 NaN。同分优先小压缩列。

CPU 参考先调用 tests/test_indexer_prologue_qw.py 的 golden，再按每字节低、高半字节解码 E2M1 Q/K 并乘对应 E8M0 尺度。按块号顺序展开并裁剪合法列，按上述 s 和 a 递推，按 (-a[32],压缩列号) 取前 k，再按列号升序并补 INT_MAX。以 indexer_prologue_qw 输出 Q 按 int8 重解释、尺度按 descale_q.view(torch.int16).reshape(T,32,2) 重解释，W 转 BF16，再调用 fp8_fp4_sparse_mqa_logits_topk 为上板逐元素精确参考。未覆盖 paged sparse、跨调用复用 Q/W 或外部消费者。
