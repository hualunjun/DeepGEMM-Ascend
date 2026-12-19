# PMQA TopK 优化记录与复测数据

本目录对应 `ylx_pmqa_topk` 分支在 `a4c7a37` 之后的改动。完整接口、流水图、UB 预算和分核条件见[算子设计](../paged_mqa_logits_topk.md)。[连续和分页 MQA 对比](../mqa_logits_vs_paged_mqa_logits.md)解释了逻辑列和页表的关系。

## 1. 代码怎么走

| 入口 | 负责的工作 | 容易出错的边界 |
| --- | --- | --- |
| [Python 绑定和输出分配](../../csrc/apis/attention.hpp) | `paged_mqa_logits_forward` 校验 Q、权重、长度、元数据，决定整行或拆分 KV。融合接口只分配 INT32 索引和必要的跨核工作区 | 输出列号相对当前请求，短行补 `INT32_MAX`。Q Scale 非目标步长时仍需转置 |
| [主机 JIT](../../csrc/jit_kernels/mqa_logits.hpp) | `launch_paged_mqa_logits` 按 dtype、页长、查询数和核数选模板，传入 `group_six` 和池容量 | 只对满足约束的拆分 KV 配置启用六行模板 |
| [设备调度器](../../deep_gemm/include/deep_gemm/scheduler/paged_mqa_logits.hpp) | `paged_q_block_rows` 限制每个请求的块大小。`get_kv_token_offset` 统一计算逻辑偏移 | 访问顺序可旋转，回绕模数必须是向上对齐的长度 |
| [AIC/AIV 主循环](../../deep_gemm/include/deep_gemm/mqa_logits.hpp) | `mqa_logits_core_impl` 中 AIC 计算矩阵，AIV 搬运 scale、规约头和维护候选。`stage_first_pair` 分担完整 Split 的首对页读取 | AIC、scale 预取和 AIV 必须使用同一页序、掩码及槽位 |
| [分页选择与合并](../../deep_gemm/include/deep_gemm/paged_mqa_topk.hpp) | `Workspace` 复用 UB，`merge_segments` 恢复逻辑列顺序，`finish_row` 和 `finalize` 处理核内结果与跨核候选 | 只有本段头规约完成的列可以参与选择。非对齐尾段按每行实际长度裁剪 |
| [公共 SIMD 选择](../../deep_gemm/include/deep_gemm/simd/sparse_mqa_topk.hpp) | 编码 BF16，按阈值压缩并稳定重建池。`reset<Count>` 允许一次初始化三个池 | 默认仍初始化两个池，保留原稀疏调用方式 |

### 根据工作负载选择路径

- **独立解码行**。B96S1 的 32K 场景中，AIV 在预取 scale 时带上头两个 64-token 页。AIC 搬余下六页。两者复用原有同步槽，尾块按实际长度走原路径。
- **同请求多行**。B8S6 长 KV 若按 4+2 行遍历会两次加载同一段 KV。六行模板用 64、64、32、32 四个 M 方向的矩乘 tile，共用 L0B，每个 AIV 维护 3 个 4608 槽的池。设备端仍逐请求决定块长，超过 6 行使用 4 行分块。
- **共享物理前缀**。不同请求编号也可能指向同一物理首页。整行调度满足条件时，按核号把首个访问位置分散到多个完整 Split，按逻辑列合并前后两段。首页匹配只决定起点，不会把不同请求的页表当成同一张。若只有局部组共享且与参照行不同，仍可能走顺序扫描。
- **短行与超长行**。整行分核且 K=512 时，最多 8192 列的行将全部键放在 UB 中。8193～65536 列使用 16 位逻辑列和 2816 槽紧凑池。其他配置可使用宽索引池。拆分 KV 时只在核间传递局部候选，合并时保留全局逻辑列号。

## 2. Golden 与精度检查

在仓库根目录执行。CPU 脚本只依赖标准库，支持输入一行预先计算的有效 BF16 分数，也能接收反量化的 `q[H,D]`、`pages[N,P,D]`、`weights[H]`、`block_table` 和 `length`。后者用 Python 浮点数实现打分公式，验证页序和逻辑，不能模拟设备上的每一次舍入。

```bash
python3 tests/pmqa_topk_golden.py
echo '{"k":2,"scores":[1,5,5,3],"actual":[1,2]}' > /tmp/pmqa_row.json
python3 tests/pmqa_topk_golden.py /tmp/pmqa_row.json
```

[CPU Golden](../../tests/pmqa_topk_golden.py) 按分数从高到低取 K。同编码时较小逻辑列优先，正零排在负零前。最后按列号升序输出。可传入 `actual` 和可选的 `reference`，检查有效列范围、递增、无重复、填充、分数多重集和严格大于 95% 的集合重合率。分母为 `min(K, length)`，空行只检查填充。

[NPU 回归](../../tests/test_paged_mqa_topk.py) 使用非融合 PMQA 有效列作为 Golden 输入，要求融合输出与稳定选择逐项相等。`--bench` 另对照 DeepSelect，允许边界同分导致索引不同，同时检查所选分数和逐行重合率。[共享页探针](../../tests/pmqa_topk_shared_prefix.py) 只改变物理页共享关系，核对融合输出是否逐项一致。三条对照路径均读取相同的 Q、权重和页表。请在映射好空闲 NPU 的 CANN 环境中执行。

```bash
PYTHONPATH=. python3 tests/test_paged_mqa_topk.py
PYTHONPATH=. python3 tests/test_paged_mqa_topk.py --bench --kv 8 16 32 64 --output perf.json
PYTHONPATH=. python3 tests/pmqa_topk_shared_prefix.py
```

## 3. 单算子实测

下表选自各优化阶段的同机对照，每行是当时那组测试的结果。不同实验使用的种子、迭代方式和版本有差异，不跨表计算加速比。固定 MXFP4、H32、D128、P64、K512，只输出升序索引。

| 全量 32K KV | 本地 µs | Liu µs | 小算子链 µs | 与小算子链最低重合 |
| --- | ---: | ---: | ---: | ---: |
| B96S1 | 85.380 | 101.771 | 124.618 | 504 / 512 |
| B16S6 | 41.190 | 43.390 | 49.769 | 503 / 512 |
| B8S6 | 26.793 | 42.737 | 28.608 | 504 / 512 |

| 记录 | 内容 |
| --- | --- |
| [独立解码与多行基线](../paged_mqa_logits_topk_b96s1_950dt.csv) | B96S1 和 B16S6，种子 47、2026，`combined` 为汇总行 |
| [六行分块](../paged_mqa_logits_topk_b8s6_dense_950dt.csv) | B8S6，15 个全量稠密 KV 长度 |
| [历史稠密测试](../paged_mqa_logits_topk_dense_950dt.csv) 和 [布局汇总](../paged_mqa_logits_topk_dense_layouts_950dt.csv) | 六行优化前的 88 组形状、12 种布局 |
| [压紧 KV 测试](../paged_mqa_logits_topk_b8s6_950dt.csv) 和 [流式池对照](../paged_mqa_logits_topk_streaming_950dt.csv) | 实际参与长度见 `effective_k`，不能当作长 KV 全量稠密测试 |
| [共享前缀](shared_prefix.csv) | 209 单卡合成输入，固定 B16S6，6 次实验各轮换 7 轮。`requests_per_group` 为共享 511 页的请求组大小，1 表示物理页独立 |

209 的共享页单卡对照与独立页输出逐项相同，对 DeepSelect 的逐行最低重合率为 98.24%。每组 16 个请求共享时，两次实验融合中位数为 43.780 和 43.805 µs，小算子链分别为 53.431 和 53.390 µs。8 个长度的变长及全同分探针也通过。数据来自原实测脚本，仓内版本已整理入口并复用 `test_attention.py` 的量化工具。

## 4. 模型端到端复测

参见[模型适配说明](https://github.com/hualunjun/Ascend-Cloud-CI/blob/ylx_pmqatopk/doc/pmqa-topk-decode.md)。209 使用 CANN 9.3、DeepInfer `8718019` 加 Decode 改动，把本分支单输出实现编入 `7fd57a4` 部署扩展。DP8、EP8、TP1，每卡 B16S6，原始输入 65536 token，NextN=5。仅切换稠密分页融合开关，候选双输出关闭。原融合版为共享前缀错峰优化前的本地实现。小算子链和优化版各两轮，原融合版一次。

| 路径 | 正式 tokens/s | 步时 P99 ms | 请求 P99 s | 整批 tokens/s | Forward ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 小算子链 | 6893.37 | 24.526 | 21.315 | 6143.13 | 19.9143 |
| 原融合版 | 6855.04 | 24.372 | 21.716 | 5718.60 | 19.9529 |
| 优化版 | 6939.86 | 24.287 | 21.441 | 5788.04 | 19.9113 |

相对小算子链，优化版正式吞吐增加 0.67%，整批吞吐降低 5.78%。每个完整 Forward 的 3 个 PMQA 段合计减少 42.81 µs，其他部分合计增加 39.78 µs，Forward 平均只减少 3.03 µs。两轮的差异大于这一数值。第 877 步后融合版还剩 105 个 token，最慢请求又执行了 92 步。观测不足以把尾部差异归因于某个算子或同分规则。

- [端到端汇总](e2e.csv)、[分窗口数据](decode.csv)、[独立启动指标](performance.csv)。正式窗口每轮预热 32 步后取 60 步，合并样本求步时 P99。共同满批窗口每轮 386 步。`performance.csv` 中 `step` 和 `p99` 为毫秒，`core` 与 `dur` 为微秒。
- [整批完成](completion.csv)、[请求耗时](request_latency.csv)、[原融合与优化版的输出计数](token_counts.csv)。128 路封闭批次合计输出 130944 个 Decode token，计至最后提交，排除采样导出。请求完成时间按每卡活跃请求数下降时的提交时刻估算。每轮取第 127 个请求的完成时间作为 P99，再对轮次取平均。输出数量相同不能证明生成内容相同。
- [Forward 汇总](forward.csv)、[逐图明细](forward_detail.csv)、[打分核计数器](pmqa_pmu.csv)。rank 0 每轮取 5 个完整目标图，按首尾设备时间戳计算跨度。全流忙时取区间并集，主流耗时分解不重复计入辅助流。首轮与此次复测单列。旧版对照 `control/B2` 和首轮优化 `B2` 属于不同实验。
