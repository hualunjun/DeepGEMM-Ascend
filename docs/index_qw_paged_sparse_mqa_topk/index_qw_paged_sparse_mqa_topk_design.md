# 分页 QW 融合实现

按每个 AIV 计算，Q/W 采用 8 头一组写回，峰值为 163840 + 64×8×(64+4) = 198656 B。常规 FIRST 的 UB 上界为 217856 B，短 FIRST 为 219904 B，REUSE 为 213760 B。各阶段分时使用 221184 B 以内的空间，最小余量为 1280 B。SIMT 需要额外共享内存，参见[启动排障](plans/troubleshooting.md)。复用的底层投影、排序及 DMA 仍使用仓库已有指令，新增入口只负责编排，不新增向量算术。

1. python 共用分页元数据配置校验和 FIRST/REUSE 状态转换。新增内部 pybind 入口先用 ipqw::prepare 生成 int8[T,32,64]、int16[T,32,2] 及 BF16[T,32] 的临时空间。将 Q 和 SF 的视图增加长度 1 的序列维。沿用 paged_sparse_mqa_logits_forward 的 cache、metadata 校验、工作区和 dry_run 双特化。全选路径交给原入口处理，FIRST 写快照，REUSE 直接出索引。
2. 常规路径仅发射一个 __mix__(1,2) kernel，网格使用准备 metadata 时的全部核，UB 预算 216 KiB。ipqw::run<64,false,qw_sparse::StoreSparseWeights,8> 复用原 QW 与 BF16 写回。Q 与 W 沿用双缓冲，T≤128 且核数≥24 时前 16 核负责 Q，其余核分担 W。大 T 保持 16 或 32 头的计算分组，每 8 头写回数据和尺度，其他原入口仍默认每 16 头写回。FP32 乘 scale 后 Reg Cast 按 RINT 转 BF16，掩码 32 头，单行写 64 B，输入读满 256 B 仍在分数槽。输出重用 128 KiB 偏移之后 4096 B。GM 交接每行 2048+128+64 B。
3. 每核本地 PIPE_ALL 排空旧流水。所有 AIV 通过 mode 0 的跨核信号 1 在 MTE3 发布、MTE2 等待，再通过独立的组内信号 9 通知 AIC，AIC 在 MTE2 分别等两个 AIV。该信号避开分页计算组内 0..8 和行合并跨核 0。无任务核也参加交接，不以 Q 行数提前返回。只初始化一次设备状态。
4. 提取原 paged_sparse_mqa_logits_impl 主体为内联函数。FIRST 与 REUSE 沿用每个核的两段 SplitKVRange。B=8、候选宽度≤2048、k≤1024 时 FIRST 使用双分数缓冲，其他 FIRST 单缓冲。REUSE 从 64 token 紧凑页读取，保留原有 KV 预取和双分数槽。每片 512 个 token，6 级 L1 KV 缓冲。候选宽度超过 k 时分配 BF16[T,align(width,16)] 以合并跨核行。常规 FIRST、短 FIRST 和 REUSE 沿用原 216 KiB UB 模板静态断言。分阶段复用 UB，既有 Q 短尺度、部分尾块和短输出仍使用按实际字节数的对齐传输。每块最少 8×64 B 数据与 8×4 B 尺度。
5. 以两份独立 metadata 对比原 QW、Cast、Paged Sparse TopK 串联与单核，校验压缩索引完全一致。测试换 Q/W、快照复用、交替入口、空行、尾块、同分、两种页宽、跨核长行和编译模式。性能取 msprof Task Duration，分别记录 FIRST 与 REUSE，主测 T=96，16×6 和 96×1，KV=65536。
