# QLI v2 代码说明与测量入口

[运行时代码](https://github.com/hualunjun/DeepGEMM-Ascend/tree/qqy-qli-final) 来自 [qli-qqy 的 4c74d27](https://github.com/hualunjun/DeepGEMM-Ascend/commit/4c74d2793ecb3d79b068e22652698134607666ba)，基于 `fd5d22d` 整理。两条交付分支的 `csrc/` 与 `deep_gemm/` 内容相同。下文聚焦模型的稠密 Prefill。原分支的共享代码也提供分页接口，模型本次未启用分页融合。

| 要核对的问题 | 数据与代码入口 |
|---|---|
| 新旧融合版本在同一八卡模型上的实际差异 | [FullQ 实测、分层耗时及各轮数据](fullq/README.md) |
| 单卡和未融合 MQA + DeepSelect 对比 | [45 组单请求](unfused/comparison_45.csv) · [10 次交错采样统计](unfused/grid_stats.csv) · [反序复测](unfused/reverse.csv) |
| 历史模型形状在单卡上的合成输入回放 | [22 组回放](unfused/replay.csv) · [汇总](unfused/model_summary.csv) · [早期全局索引方案](../mqa_topk_prefill.md) |
| 与 DSL QLI 的差别以及优化前后的消融 | [优化分析](README.md) · [90 组明细](comparison.csv) · [图表](v2.html) |
| 参考结果和正确性 | [Golden 用法](golden.md) · [参考实现](../../tests/golden_mqa_topk.py) · [候选块回归](../../tests/test_mqa_candidates.py) |
| 模型端如何传入两类输出 | [FullQ 模型适配](https://github.com/hualunjun/Ascend-Cloud-CI/blob/qqy-qli-comment/doc/qli-fullq.md) |

## 1. 输入与输出

[Python 入口](../../deep_gemm/__init__.py#L76-L83) 导出 `fp8_fp4_mqa_logits_topk`。[宿主接口](../../csrc/apis/attention.hpp#L228-L374) 检查张量、选择配置、分配结果，然后调用 [JIT 封装](../../csrc/jit_kernels/mqa_logits.hpp#L32-L115)。以下示例中 `ks[i]` 和 `ke[i]` 给出第 i 个 Q 可以访问的拼接 KV 半开区间，均为设备上的 int32 向量。模型的多请求区间由 metadata 提供。

```python
args = ((q, q_scale), (k, k_scale), weights, ks, ke)
op = deep_gemm.fp8_fp4_mqa_logits_topk
tokens = op(*args, max_seqlen_k=bound, topk=512)
blocks = torch.empty((q.shape[0], 2048), device=q.device, dtype=torch.int32)
source_tokens = op(*args, max_seqlen_k=bound, topk=512,
                   candidate_blocks=blocks, candidate_block_size=8)
```

- MXFP4 的逻辑 Q 为 `[Q,32,128]`，K 为 `[packed_K,128]`。各两个值打成一个 int8，末维变为 64。Q scale 可展平为 `[Q*32,2]`，K scale 为 `[packed_K,2]`，每个 int16 存两个尺度。BF16 头权重为 `[Q,32]`。强制区分单条请求的长度上限 `bound` 与全部请求拼接后的 `packed_K`。
- 得分为 `sum_h w[i,h] × ReLU(dot(Q[i,h], K[j]))`。令 `j` 遍历可见 KV，选分数最高的 token，输出按编号升序。稠密接口支持 1 至 4096 的 TopK。默认结果是 int32 相对编号，缺项补 INT_MAX。可选 `return_global_indices=True` 由设备把每行起点加回并补 -1，要求 MXFP4、H32、D128、K512、每行上限不超过 131072，拼接长度在 int32 范围内。
- 双输出使用 MXFP4、H32、D128、K512。候选缓冲区为同设备连续 int32 张量，宽度须为 8 的倍数且在 8 至 4096，块长为 8 或 16，每行至多 32768 块。每块取有效 token 的最大分，最后一个非空块必选。块号始终是序列内编号，升序排列，补 -1。候选块由全部可见得分产生，只统计入选的 512 个 token 会漏块。
- 输出为一个 token 张量，第二份数据原位写入 `blocks`。普通相对索引路径允许临界同分选不同位置。双输出按 DeepSelect 页序处理同分。检查精度时应分别统计分数、集合、顺序、填充和块号。

## 2. 从调度到写回

```mermaid
flowchart LR
  Q[Q 和尺度] --> M[Cube 分片点积]
  K[共享 KV 和尺度] --> M
  M --> F[FIX 交替写入 UB]
  W[头权重] --> R[Vector 激活及加权归约]
  F --> R
  R --> T[按可见区间筛选 token]
  T --> O[Top512 编号]
  R --> C[候选源层按块取最大值]
  C --> S[保留末块并选择块号]
  S --> B[共享候选输出]
```

[MQALogitsScheduler](../../deep_gemm/include/deep_gemm/scheduler/mqa_logits.hpp#L22-L110) 将 Q 行按组分给各核，组号从核号开始，每轮增加核组总数。组内取最小起点向下对齐到 8，按最大终点切成 512 个 KV 位置一片。Vector 只消费各自 `[ks,ke)` 范围，组内跨请求时扫描区间可能变大。行归属固定，整行选择无需跨核合并。

**四行只适用于部分模板。** 本次 32 个核组，每组一个 Cube 和两个向量子核。模板参数中的 `mad_m` 还要经过设备端分派，不能直接解读为一组 Q 的行数。

| 稠密条件，H32/D128/Top512 | 每个核组每个任务的 Q 行数 | 实际 Cube M × N × K | 选择状态 |
|---|---:|---|---|
| 普通相对索引、长行、Q 至少为核数的四倍 | 16 | 64 × 512 × 128 | 8 个 Q-head tile，每次 MAD 覆盖 2 个 Q，在线筛选 |
| 普通相对索引，短行、Q 等于核数的四倍且物理 KV ≤8192，命中 3510 特化 | 4 | 32 × 512 × 128 | 整组都不超过 K 时直接输出，否则用短环形缓冲区 |
| 双输出相对索引，物理 KV ≤16384 且所有块均能装下 | 4 | 64 × 512 × 128 | 缓存短行键，直接写出有效块号 |
| 双输出相对索引，其他物理 KV ≤131072 | 4 | 64 × 512 × 128 | 有界在线筛选，根据上限选择索引宽度 |
| 双输出相对索引，物理 KV >131072 | 4 | 32 × 512 × 128 | 通用在线路径，宽索引 |

普通模板见 [运行时选择](../../csrc/jit_kernels/mqa_logits.hpp#L75-L81) 和 [设备端行数计算](../../deep_gemm/include/deep_gemm/mqa_logits.hpp#L1184-L1256)，双输出见 [容量选择](../../csrc/jit_kernels/mqa_logits.hpp#L44-L61) 与 [行数和 MAD 分块](../../deep_gemm/include/deep_gemm/mqa_logits.hpp#L1390-L1406)。本表只列匹配条件的主要路径。以 Q=4096 的模型普通层为例，4096/16=256 个任务，32 个核组各轮转 8 次。源层 Q=135 时有 34 个四行任务，最后一组只有 3 个有效 Q。

### 优化点和生效条件

1. [算分与选择共用一条流水](../../deep_gemm/include/deep_gemm/mqa_logits.hpp#L778-L884)。Cube 做点积，FIX 供给得分，Vector 归约为 BF16 排序键。主路径不向全局内存写出完整 logits 矩阵。Q 和 KV 加载分别配置 2 和 4 个阶段。对于有界在线路径，在归约后提前释放得分槽，使下一片的 FIX 可以与当前片筛选重叠。
2. [在线 Top512](../../deep_gemm/include/deep_gemm/online_select.hpp)。在 UB 中保留键、位置和阈值，分片过滤，空间不足时收缩为 Top512。默认缓冲容量为 1536。范围超过 16 位时在压缩中保留位置高位。写回前完成最终裁剪，打包为 int32。普通层的默认路径无须为每个 token 同时保留一份块号。
3. [候选归约](../../deep_gemm/include/deep_gemm/mqa_candidates.hpp)。将相邻键逐级做最小值归约，键越小分数越高。完整对齐片直接归约，跨块片只暂存一个 512 元素 tile。末块写入最高优先级。块选择复用 token 选择的页序空间。
4. [短行页序](../../deep_gemm/include/deep_gemm/mqa_page_order.hpp) 和 [连续编号生成](../../deep_gemm/include/deep_gemm/mqa_topk_select.hpp)。短行缓存路径按页数展开，合并模运算并用定点乘法求余。所有块能装下时直接向量化生成 int32 块号和 -1，并预取下一组权重。详见[逐项消融](README.md)。物理 KV 超过 131072 的源层不会命中这些短行特化。
5. [可选全局模式](../../csrc/apis/attention.hpp#L329-L354) 用每请求上限选择模板，两个尺度张量连续时可走行主序路径，写回 token 时处理偏移和填充。带候选的全局模式还可将短尾波拆成单行调度。启用条件和默认路径不同，不能把该模式的收益计入相对索引实测。

## 3. 如何读性能表和复核

- [单请求对照](unfused/comparison_45.csv) 使用 Ascend 950DT、CANN 9.2.1、种子 47，每种配置交错 10 次。Q 为 512 至 8192，K 为 512 至 131072。除末行外 `end[i]=max(0,S2-S1+i)`，末行可见 S2。单请求预先整理尺度布局，按 op_summary 的设备任务时间求和后取中位数，单位 µs。`token` 与 `dual` 分别代表普通和带候选，`local` 为默认相对索引，`global` 为可选全局索引。未融合双输出基线用 amax、scatter 与独立 DeepSelect 选择块，和模型的专用块归约实现有差别。
- [形状回放](unfused/replay.csv) 使用多请求的拼接长度与区间生成合成输入。`baseline_us` 是分块未融合，`unfused_full_us` 是整批未融合。汇总表的加速比以全局模式为分母。该组可比较内核及调用开销，端到端结论见[模型实测](fullq/README.md)。
- [DSL 对照](comparison.csv) 的 `v2_before_us` 指较早的 `ba1c0cb`，`v2_after_us` 指优化后的版本。八卡对照另取 liuaimu 旧融合为 V1。三组对照的基线、输入和计时范围各不相同。
- 先运行 `python3 tests/test_dense_mqa_cv_schedule.py` 和 `python3 docs/mqa_topk_v2/validate_order.py` 检查调度与页序，再按 [Golden 说明](golden.md) 校验真实设备上的 token 和候选块。Golden 只用于正确性，编译、CPU 排序和拷回不纳入性能。
