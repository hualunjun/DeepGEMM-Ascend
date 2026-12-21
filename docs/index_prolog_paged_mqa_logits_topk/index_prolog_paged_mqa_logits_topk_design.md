# index_prolog_paged_mqa_logits_topk 设计

## 调度与同步

沿用项目的 pybind、JIT 和单个 MIX(1,2) grid。每个物理核有 1 个 AIC 和 2 个 AIV。编译期按 K 投影计划、页大小 B、选择模式和候选块大小特化。设备只初始化一次。Q/W 与 K 使用 index_prolog::plan 和 run_prolog，在小批量时分核并行，已有的预填充流水保持不变。W 复用 StoreSparseWeightsAt<241*1024>，FP32 乘 softmax_scale 后用 Reg::Cast CAST_RINT 写 BF16。常规路径暂存 Q int8[T,32,64]、SF int16[T,32,2]、W BF16[T,32]。通用 K 路径还需 BF16[S,128]。

所有 AIV（含空闲与只处理 K 的核）在写回后执行 SyncAll<true,{PIPE_ALL,PIPE_MTE2}>。每个 AIV 用 PIPE_MTE2 的 tag 10 通知本核 AIC。AIC 排空 PIPE_ALL 并等两个子核，再开始第二阶段的 MTE2。这样即使多个请求通过不同页表读取其他核的 K，数据也已写回。分页 MQA 的分数与 SF 使用低位 tag，SF 为 3 至 6。普通全选路径 max_context_len≤topk 且无候选块时省掉 Q/W，只运行 K 并在本核排空后按长度输出索引。该分支不读缓存，无跨核依赖。

## 数据布局和存储

提取两种分页设备入口的计算体供原核和新核共用。原核的 Q 比例因子保持 Major::MN，新核使用 Major::K，跨度为 2 个 int16，直接用 copy_gm_to_l1_mx 完成布局转换。每行 Q 数据 64 B、每 token 的 Q SF 共 128 B、W 共 64 B。页内 K 数据偏移 64×行号，SF 偏移 64×B+4×行号，页基址用 64 位字节跨度。逻辑页大小为 64 或 128。按 SPLIT_KV=512 处理 KV，Q/CD 为双缓冲，KV 四级。整行调度由核数和 T 决定，indices 标识共享页表的相邻行。无需额外元数据 kernel。

两阶段复用同一块 248 KiB UB。第一阶段使用原有缓冲区，W 的 BF16 结果从 241 KiB 开始，每行 64 B，独立于分数和正余弦表。第二阶段复用 mqa_logits_core_impl 的静态边界检查，累加区为 1 或 2 份 M×512 BF16，M 为 32 或 64。权重区为双缓冲，接两份局部 logits、头部暂存和至多两份 512×4 B 页 SF。其后按 256 B 对齐分配选择区。短行（≤8192）缓存整行，长行 K=512 在线合并，其他长行走通用流式选择。候选块走独立的在线分支，M=32。沿用已有 TopK 尾行处理，输出跨度按 8 个 int32 即 32 B 向上取整。复用现有向量指令和掩码，无新增 VF。

W 的 FP32 区间为 [232,240) KiB，末行完整寄存器多读 128 B 仍在 1 KiB 的空隙内，BF16 区间为 [241,245) KiB。按 256 B 向量宽度，分页阶段短行、在线、通用、候选分支的 UB 上界分别为 234752、183712、154368、249920 B，均小于 253952 B。
