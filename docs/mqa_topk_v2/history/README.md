# Dense FullQ 的历史对照

这些数据用于解释第 20 层的优化来源。各实验的提交、对照窗口与运行时参数不同，只在同一个实验内部计算变化率。当前相对版的 131088 档位见[正式对照](../validation.md)和 [TTFT 明细](../ttft-and-order.md)。以下没有全局索引新版的整模成绩。

## 1. 从未融合到普通层、候选层分别开启

[模型 8718019](https://github.com/hualunjun/Ascend-Cloud-CI/commit/87180193664715eef97fe4ece0b6b80c3700e039) 配合[算子 4c74d27](https://github.com/hualunjun/DeepGEMM-Ascend/commit/4c74d2793ecb3d79b068e22652698134607666ba)。八张 950DT，DP8、EP8、TP1，Eager，真实权重和随机输入。每个窗口 1,024 个请求，每请求复用前缀 97,536 个 token，新算 2,816 个，输出 1 个。各列为 4 个交错窗口的均值，TTFT 包含排队。

| 组 | 处理方式 | 新增 token/s | 平均 TTFT（ms） |
|---|---|---:|---:|
| A | 分块 MQA 和独立 DeepSelect | 205,796.76 | 855.45 |
| C | 第 2、8、14 层使用普通相对融合 | 218,411.01 | 805.97 |
| B | 在 C 基础上，第 20 层启用相对索引和候选块双输出 | 219,440.51 | 802.24 |

本轮 B 相对 A 吞吐提高 6.63%，相对 C 提高 0.47%。B 和 C 的差别包括了第 20 层从未融合转为融合的全部变化。新版报告中 L 和 R 的第 20 层已同时开启融合，只比较候选路径优化的增量。

[逐轮](fullq-timing.csv) · [配对](fullq-paired.csv) · [设备分项](fullq-components.csv) · [索引重合](fullq-overlap.csv) · [另一次 V1 与 V2 的融合对照](https://github.com/hualunjun/DeepGEMM-Ascend/blob/91d531bd8494e71c453524fe38e5f56922aaa40c/docs/mqa_topk_v2/fullq/README.md)

## 2. 普通层相对、候选层全局的混合实验

混合实验在[模型 a9cce5f](https://github.com/hualunjun/Ascend-Cloud-CI/commit/a9cce5fb749fbc416ce853738df6d33777240d8b) 上临时限制全局索引只用于第 20 层，稠密算子取自 4c74d27。第 2、8、14 层返回相对 token，第 20 层返回全局 token 和局部候选块。保持原稀疏、分页、MoE 等路径。此实验为已知长度 100,352 的请求临时将传入第 20 层的上限从 131088 改成 131072。这个条件仅适用于当时的固定负载。最新两个分支都保留原始上限。

| 组 | 八卡配对数 | 新增 token/s | 平均 TTFT（ms） | 第 20 层调用链（µs/步） |
|---|---:|---:|---:|---:|
| U 未融合 | 8 | 205,972.47 | 854.74 | 1,991.53 |
| H 混合 | 8 | 220,164.78 | 799.61 | 375.81 |

同进程配对吞吐提高 6.89%。设备任务为 rank 0 单独回放 64 步的平均值，候选区初始化另计。首 token 一致 6,072/8,192（74.12%）。抽检中第 20 层的 6,198 行 token 和候选块逐项相同，普通层仍有边界同分替换。

[逐轮](hybrid-timing.csv) · [配对](hybrid-paired.csv) · [逐形状](hybrid-shapes.csv) · [设备分项](hybrid-components.csv) · [精度抽检](hybrid-checks.csv)

## 3. 迁移估算和实测

此前用候选层的全局核耗时加上旧相对版索引处理时间，估算保留相对输出后的单步调用链。下表前两行是事前估计，最后一行是同轮次对照实测。不同批次不可直接相减。

| 第 20 层调用链 | 旧相对版（µs） | 优化后（µs） | 耗时下降 |
|---|---:|---:|---:|
| 单算子回放估算 | 447.10 | 336.27 | 24.79% |
| 模型回放估算 | 515.54 | 388.90 | 24.56% |
| 131088 档模型回放实测 | 496.85 | 376.39 | 24.24% |

[估算分项](candidate-estimate.csv) · [最新模型实测分项](../components.csv) · [历史 45 组单算子对照](https://github.com/hualunjun/DeepGEMM-Ascend/blob/91d531bd8494e71c453524fe38e5f56922aaa40c/docs/mqa_topk_v2/unfused/comparison_45.csv)

[历史独立精度回放](standalone-checks.csv) 使用 4c74d27，在 11 种普通形状和 11 种候选形状上分别以种子 47 生成合成输入。普通相对路径选中分数一致，ID 重合 99.445044%。全局路径该批 45,056 行逐项一致。两种双输出路径各有 2,154 行 token 和候选块逐项一致。这个回放没有加载模型权重，不能据此推断整模首 token 一致率。
