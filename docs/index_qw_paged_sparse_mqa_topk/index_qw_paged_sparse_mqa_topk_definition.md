# Index Q/W + Paged Sparse MQA Logits + TopK

`deep_gemm.index_qw_paged_sparse_mqa_topk(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, kv_cache, metadata, num_max_sparse_blocks, sparse_block_kv, topk, *, softmax_scale, sorted_index=True)`

适用于 dav-3510 的 MXFP4 分页检索，输出仅为 int32[T,topk] 的紧凑候选列号。前八项与 indexer_prologue_qw 相同。T∈[1,262144]，x 为 BF16[≥T,5120]，qr 为 E4M3FN 或原始字节 [T,1280]，wqb 为同类 [4096,1280]，ww 为 BF16[32,5120]，两权重采用 FRACTAL_NZ。两组 E8M0 尺度每行 40 字节，sin/cos 为 FP32[T,64]。softmax_scale 有限。KV 是 uint8[P,L,1,68]，P>0，页宽 L=64 或 128，按每页先放 L×64 字节数据再放 L×4 字节尺度，可有页间填充。

1. 复用 QW 投影。以 tests/test_indexer_prologue_qw.py 的 golden 为 CPU 参考，字节输入先按 E4M3FN 重解释。将每头最后 64 维做 RoPE，按 32 元素一组量化为 E2M1，每字节低、高半字节依次存两个通道。按位重解释为 int8[T,1,32,64]，相邻两个尺度字节重解释为 int16[T,1,32,2]。W 为 BF16_RNE((FP32(x[:T]) @ FP32(ww).T) * FP32(softmax_scale))，先缩放再转 BF16。
2. 令 B∈{8,16}，候选块容量 C 为 L/B 的正整数倍，C×B≤16384。元数据由 get_paged_sparse_mqa_logits_metadata 用同一设备、T、C、B、L、核数和 torch.int8 生成。上下文 n≥0，前 min(C,ceil(n/B)) 个块编号严格递增，满足 0≤id×B<n。相同请求的行连续、所用页表映射相同，引用的逻辑页和物理页均有效。调用方保证这些设备数据约束。
3. FIRST 按页表构建 compact KV 快照。REUSE 读取同一份快照，Q/W 每次更新。与已有 paged sparse logits 和 TopK 入口共享状态。仅真实成功提交后切换状态，dry run 和参数错误保留 FIRST。若更新 KV，应重新准备元数据。C×B≤topk 时沿用原有全选路径，FIRST 仍构建快照，以便下一次用更小的 k。
4. CPU 参考按块顺序展开 [id×B,min(n,(id+1)×B))，查页表，解码 E2M1 和 E8M0。有效列 j 的 s[h]=BF16(max(0,Q[h]·K[j]))，a[0]=0，顺序执行 a[h+1]=mula_bf16(a[h],s[h],W[h])，h=0..31。有效 logits 无 NaN。按原核 BF16 位键从小到大取前 topk，符号位为 1 时键为原始无符号位串，否则为位串异或 0x7fff。+0 优先于 −0，键相同优先小列。再按紧凑列号升序，空位补 INT_MAX。topk∈[1,4096]，仅支持 sorted_index=True。输出行跨度为 align(topk,8)。KV 的 stride(3)=1，stride(1)=68，stride(0)≥68L 且为 4 的倍数，P×L≤UINT32_MAX。设备精确对照为 indexer_prologue_qw、W 转 BF16 和 fp8_fp4_paged_sparse_mqa_logits_topk 串联。物理槽位还原和 KV 更新留给调用方。
