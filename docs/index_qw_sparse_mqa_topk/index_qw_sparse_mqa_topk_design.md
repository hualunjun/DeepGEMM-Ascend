# 单核设计

一个 __mix__(1,2) JIT kernel，固定 32 头和 MXFP4，沿用运行时全部 AI Core。host 复用 ipqw::prepare 的 NZ、设备、尺寸和 ND 校验，以及 sparse_mqa_logits_forward 的 metadata、输出、行容量和 workspace 规划。所有候选都入选时调用原 all_indices 路径。常规计算如下。

1. ipqw::run<64> 保留原 CV 并行及 Q 双缓冲。通过模板特化 W 写回，在 Reg VF 内每次取 32 个 FP32，以 Muls 缩放，Cast BF16 (ZERO, NO_SAT, ZEROING, CAST_RINT)，StoreAlign DIST_PACK_B32，同原版 V→MTE3→S 完成写回。W 输出取已空闲的正弦表 UB，偏移 128 KiB，最多 64×32×2=4096 B。Q 分组路径 UB 前 128 KiB 两个 64 KiB 分数槽，正余弦各 16 KiB，打包区最多 64 KiB、尺度 4 KiB。W 阶段两槽至多 64 KiB。中间 GM 每行 Q 2048 B、SF 128 B、W 64 B，SF 按相邻两字节解释。
2. W 的 __aicore__ 写回封装通过 asc_vf_call 调用 __simd_vf__，直接传递 ub_ptr 物理地址。LoadAlign 每次读 64 个 FP32，最后一行多读 128 B 仍在预留的 32 KiB 槽内。UpdateMask 仅开启前 32 个元素，结果每行只写 64 B。原 AIC 等待本地两 AIV 释放 FIX 槽。所有核先做 PIPE_ALL，防止旧 FIX 信号 3 与下一阶段 MTE1 等待同一编号发生竞争。所有 AIV 无条件在 PIPE_MTE3 arrive / PIPE_MTE2 wait 执行跨核同步，然后分别通过 PIPE_MTE2 的 intra-block flag 6 通知 AIC。AIC 在 MTE2 等待两条通知，再开始稀疏读。包括无任务核在内都参与，屏障之后才能按 block_idx*4 >= T 退出。两阶段局部空间分时复用。无跨核 spin 或 GM 轮询。
3. 抽出原 sparse_mqa_logits_impl 的主体供两个入口共用，kSelect 逐核处理独立 4 行，每轮步长为核数×4，按每 512 KV 分片流水。UB 上限 248 KiB 由原模板静态检查，两个分数槽各 64 KiB，Gather 每级 33856 B，选择缓存依容量及位置数确定。紧凑宽度 1024、4096、8192（仅块 8 且 k=512）内在 UB 选择，更长行复用原 GM 工作区 4×min(核数,ceil(T/4))×align(width,128) BF16。沿用原有同分规则、有效尾掩码和 INT_MAX。无新增向量排序。
4. 以原串联输出逐元素校验，额外验证边界和同分；比较相同预制 metadata 的 msprof Duration。独立小 T 不能代替分页 Decode 或整层 Prefill 性能。
