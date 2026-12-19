# mqa_logits 与 paged_mqa_logits 的区别

两者用同一个公式给 Key 打分。**连续版用起止位置找到 Key，按 Query 行块分核。分页版用页表找到 Key，按请求和 KV 区间分核。** 因此，同一行输出在连续版由一个核组负责，在分页版可以由多个核组各写一段。

本文对照 DeepGEMM-Ascend 本地 `ylx_pmqa_topk` 分支的两个基础接口。下文简称为 MQA 和 PMQA。两者都输出 BF16 分数，范围不含稀疏候选块和融合 TopK。

| 关注点 | MQA · 连续版 | PMQA · 分页版 |
|---|---|---|
| Python 入口 | `fp8_fp4_mqa_logits` | `fp8_fp4_paged_mqa_logits` |
| Key 存放方式 | 全局连续的 token 数组，数据与 scale 分开 | 物理页池，每页同时存数据与 scale |
| 每行可见范围 | 全局数组中的区间 `[start, end)` | 请求内逻辑前缀 `[0, context_len)` |
| 输出第 j 列 | 全局 Key 下标 `start + j` | 请求内逻辑下标 `j` |
| 任务分配 | 固定大小的 Query 块按核号轮转 | 根据请求代价生成核边界，允许切 KV |
| 适用输入 | 已按 token 拼接的 Key、逐行滑动窗口 | 已有分页缓存、多个 Query 共享历史页 |

## 一、输入和输出

### 1.1 调用方式

以下代码展示参数之间的关系，假定输入张量已经准备好。两次调用使用相同的 Query 与权重。

```python
import deep_gemm as dg

# q_data 为 [T, H, W]，q_scale 为 [T, H, D // 64]
flat_logits = dg.fp8_fp4_mqa_logits(
    (q_data, q_scale), (k_data, k_scale), weights,
    cu_seq_len_k_start=starts, cu_seq_len_k_end=ends,
    max_seqlen_k=max_window,
)

meta = dg.get_paged_mqa_logits_metadata(context_lens, q_data.shape[1], request_ids)
paged_logits = dg.fp8_fp4_paged_mqa_logits(
    (q_data.unsqueeze(1), q_scale.unsqueeze(1)), kv_cache, weights,
    context_lens=context_lens, block_table=block_table, schedule_meta=meta,
    max_context_len=max_context, indices=request_ids, use_ascend_kv_layout=False,
)
```

### 1.2 参数对照

`T` 为摊平后的 Query 总行数，`H` 为查询头数，`D` 为逻辑头维。连续版共有 `N` 个 Key。分页版有 `F` 个物理页，每页 `P` 个 token，页表每行有 `M` 项。设备可用核组数为 `C`。每个 Key 由所有查询头共享。

| 参数 | MQA | PMQA |
|---|---|---|
| `q[0]` | `[T,H,W]` | `[T,1,H,W]`，第二维固定为 1 |
| `q[1]` | INT16 `[T,H,D/64]` | INT16 `[T,1,H,D/64]` |
| Key 数据 | `kv[0]` 为 `[N,W]`，类型与 Q 一致 | `kv_cache` 为 UINT8 `[F,P,1,W+D/32]` |
| Key scale | `kv[1]` 为 INT16 `[N,D/64]` | 放在每个物理页的数据区之后 |
| `weights` | BF16 `[T,H]` | 同左，每行每头一个权重 |
| 有效范围 | `cu_seq_len_k_start`、`cu_seq_len_k_end` 各含 T 个 INT32 | `context_lens` 为 INT32 `[T,1]` |
| 请求与页表 | 无需请求 ID 和页表 | `indices` 为 INT32 `[T]`，`block_table` 为 INT32 `[T,M]` |
| 调度信息 | 核内根据行号计算 | `schedule_meta` 为 INT32 `[C+1,2]`，由配套接口生成 |
| 输出 | BF16 `[T,max_seqlen_k]` | BF16 `[T,max_context_len]` |

- 两者均支持 H 为 4～64 内的 4 的倍数，D 为 64 或 128。MXFP4 用 INT8 打包，每字节两个数，`W=D/2`。MXFP8 用 `float8_e4m3fn`，`W=D`。每 32 个逻辑维度共享一个 scale，每两个 scale 打包为一个 INT16。两版 Q scale 都可直接传二维视图 `[T×H,D/64]`。
- 连续版的两个边界数组按 **Query 行** 索引。调用方应保证 `0 ≤ start ≤ end ≤ N`，`max_seqlen_k` 为正且覆盖最大的 `end-start`。即使有多个请求，也只需把各行的范围换算到拼接后的全局坐标。
- 分页版支持 P 为 64 或 128。连续相同的 `indices` 表示同一请求。核内使用请求首行的页表和末行的长度调度，因此同一请求应共享有效页表前缀，长度按行非递减。每行仍按自己的长度裁剪。页表需覆盖最长有效上下文，`max_context_len` 也要覆盖该长度。
- 两版只定义输出行的**有效前缀**。行步幅按 512 字节对齐，张量可能不连续。下游做 TopK 时应传入每行有效长度或显式屏蔽尾部，不能假定尾部为零或负无穷。

### 1.3 分页缓存的物理布局

以 MXFP4、D=128、P=64 为例，`kv_cache` 的外观是 `[F,64,1,68]`。默认布局下，一个物理页的有效载荷为 4352 字节。

```text
页内字节偏移     0                           4096                4352
                ├────────────────────────────┼────────────────────┤
                │ 64 个 Key × 64 字节        │ 64 组 scale × 4 字节 │
                └────────────────────────────┴────────────────────┘
```

按每个 token 交错读取 68 字节会读错。跨页寻址使用 `kv_cache.stride(0)`。若启用 `use_ascend_kv_layout=True`，调用方还要预先重排页内的 Key 和 scale，具体排列见[构造分页缓存的测试](../tests/test_attention.py#L353-L369)。

相关实现见[连续版输入检查与输出分配](../csrc/apis/attention.hpp#L283-L362)、[分页版接口](../csrc/apis/attention.hpp#L364-L503)和 [Python 参数绑定](../csrc/apis/attention.hpp#L565-L575)。

## 二、计算逻辑

### 2.1 相同的打分公式

令 $Q_{t,h}$ 和 $K_t(j)$ 表示应用量化尺度后的查询向量与第 j 个可见 Key。对每个有效输出位置，两版都计算

$$
\mathrm{logits}_{t,j} =
\sum_{h=0}^{H-1} w_{t,h}\,
\max\!\left(0,\sum_{d=0}^{D-1}Q_{t,h,d}\,K_t(j)_d\right).
$$

先对每个头的点积做 ReLU，再乘该头权重并沿 H 求和。权重可为负，最终分数也可为负。两者都不读取 Value，也不做 Softmax。

两个入口复用 [`mqa_logits_core_impl`](../deep_gemm/include/deep_gemm/mqa_logits.hpp#L169-L209)。一个核组由 1 个 AIC 和 2 个 AIV 组成。AIC 负责矩阵乘法，以 FP32 累加。FIX 在写入 UB 时执行 ReLU 并转成 BF16。AIV 使用 BF16 逐头加权累加，按每行有效范围写回 GM。

```mermaid
flowchart TD
    A["MQA · 全局起止位置"] --> B["连续读取 Key 和独立的 scale"]
    C["PMQA · 请求 ID、长度、页表"] --> D["逻辑页映射到物理页，配对搬运 Key 与 scale"]
    B --> E["AIC · Q 与 Key 点积，FP32 累加"]
    D --> E
    E --> F["FIX · ReLU，转 BF16 写入 UB"]
    F --> G["AIV · 乘权重，沿 H 规约"]
    G --> H["MQA · 按行起点平移，连续写回"]
    G --> I["PMQA · 恢复逻辑页序，按逻辑列写回"]
```

### 2.2 同一个输出列如何找到 Key

假设某个请求可见 130 个 token。连续版将这段 Key 放在全局区间 `[1000,1130)`。分页版以 64 个 token 为一页，页表为 `[7,2,9]`。两种布局保存相同内容，所有下标从 0 开始。

| 输出列 j | MQA 全局下标 `1000+j` | PMQA 逻辑页 `j//64` | PMQA 物理页 `block_table[t,j//64]` | 页内偏移 `j%64` |
|---:|---:|---:|---:|---:|
| 0 | 1000 | 0 | 7 | 0 |
| 63 | 1063 | 0 | 7 | 63 |
| 64 | 1064 | 1 | 2 | 0 |
| 65 | 1065 | 1 | 2 | 1 |
| 129 | 1129 | 2 | 9 | 1 |

**第 65 列**在连续版取全局第 1065 个位置，在分页版取物理页 2 的偏移 1。若要把连续版的输出列还原为全局下标，需要加回该行的 `start`。分页版的输出列已经是请求内逻辑下标。长度为 130 时，两版都只使用第 0～129 列。

### 2.3 分页版额外做了什么

连续版可直接根据全局偏移读取 Key 和 scale。分页版每次处理相邻的两个逻辑页，按较小物理页号优先发起搬运。上例的前两页可能按 2、7 的物理顺序进入计算。默认布局下，AIV 还会交替预取并整理 Key scale，与 AIC 搬运的 Key 对齐。规约时根据页对互换标记恢复 7、2 的逻辑顺序。最后一页只有两个位置有效。

相关实现见[页对寻址](../deep_gemm/include/deep_gemm/scheduler/paged_mqa_logits.hpp#L154-L172)、[scale 搬运](../deep_gemm/include/deep_gemm/mqa_logits.hpp#L555-L621)、[逐头规约与页序恢复](../deep_gemm/include/deep_gemm/mqa_logits.hpp#L46-L134)和[按有效区间写回](../deep_gemm/include/deep_gemm/mqa_logits.hpp#L742-L753)。

## 三、分核与 Tiling

下文用 MXFP4、H=32、D=128、P=64、C=32 举例。**Query 块**决定一次调度覆盖哪些行，**Split** 表示一次遍历多少个 KV 列，**矩乘 tile** 表示一次矩阵运算的尺寸。三者对应不同层次。

| 参数 | MQA | PMQA |
|---|---:|---:|
| 每个 Query 块最多容纳的行数 | 16 | 16，且不跨请求 |
| 每个完整 Split 的 KV 列数 | 512 | 512，覆盖 8 页 |
| 满尺寸矩乘 M × N × K | 64 × 512 × 128 | 64 × 512 × 128 |
| 每个满尺寸矩乘覆盖的 Query 行数 | 2 | 2 |
| Q / KV / 矩乘输出缓冲级数 | 2 / 4 / 2 | 2 / 4 / 2 |

M 维合并了 Query 行和头，64 行对应 2 个 Query 各 32 个头。上述参数随数据类型和头数变化。例如 MXFP8、H=32、D=128 时，分页版选择 M=128、N=256，连续版仍为 M=64、N=512。分页版的元数据边界仍按 512 个 token 切分，一个完整的 512 列区间可用两个 256 列 Split 处理。见[连续版配置](../csrc/apis/attention.hpp#L313-L327)和[分页版配置](../csrc/jit_kernels/mqa_logits.hpp#L86-L96)。

### 3.1 MQA 按 Query 块轮转

1. 按输入顺序把 T 行分成 Query 块，块大小为 `8 × MAD_M / H`。本例为 16 行。
2. 核组 c 依次领取块号 `c, c+C, c+2C, ...`。每行的全部有效列由一个核组负责。
3. 对当前块计算各行的最小起点和最大终点。起点向下对齐到 8 个 token，从这里开始按 Split 遍历到最大终点。若矩乘 tile 内所有行都与当前 Split 无交集，可跳过该次矩乘。

这条路径不需要额外的元数据算子。Query 较少时，能领到任务的核组数受 Query 块数限制。若同一块的行指向相距很远的 Key 区间，遍历范围还可能包含中间空隙。

### 3.2 PMQA 按请求代价分配 KV 区间

1. `get_paged_mqa_logits_metadata` 按相邻请求 ID 的变化找到每个请求的首行。设该请求有 s 个 Query，末行可见长度为 L，估计工作量为 `ceil(L/16) × max(s,3)`。最小权重 3 用于计入短请求的 KV 搬运成本。
2. 对请求代价做前缀和，把总工作量分给 C 个核组。每条边界记录 `(请求首行号, 请求内 KV 偏移)`。KV 偏移落在 512-token 网格上，末尾哨兵为 `(T,0)`。
3. 核组 c 消费 `schedule_meta[c]` 到 `schedule_meta[c+1]` 之间的区间。一个核组可以跨越多个请求，一个请求也可由多个核组处理。核组在每个请求内部继续按最多 16 行的 Query 块遍历自己的 KV 区间。重复边界对应空任务。

**同一行跨核时，各核独立写入互不重叠的列。** 每个分数的 D 维点积和 H 个头的规约都在同一个核组内完成，基础 PMQA 无需跨核相加分数。若再融合整行 TopK，各核的局部候选才需要合并。这也解释了为什么基础 PMQA 的分核方式不一定适合融合 TopK。

### 3.3 同样是 48 行，任务如何分布

每个请求都有完整的 32768 个 Key，即 64 个 Split。B1S48 表示 1 个请求有 48 行，B8S6 表示 8 个请求各有 6 行。连续版将不同请求的 Key 依次紧密拼接，分页版各请求使用独立页表。两版的每行有效范围一致。

| 布局 | MQA · 领到任务的核组 | PMQA · 领到任务的核组 |
|---|---|---|
| B1S48 | **3 组**，每组 16 行，遍历全部 32768 列 | **32 组**，每组负责 48 行的 1024 列，分 3 个 Query 块处理 |
| B8S6 | **3 组**，每组 16 行，块内可能包含多个请求 | **32 组**，每请求 4 组，每组负责 6 行的 8192 列 |

以 B1S48 的同一张 `[48,32768]` 输出矩阵为例，以下区间均为左闭右开。

```text
MQA   按行分配                      PMQA  按列分配
核组 0   Q[ 0,16) × KV[0,32768)     核组  0   Q[0,48) × KV[    0, 1024)
核组 1   Q[16,32) × KV[0,32768)     核组  1   Q[0,48) × KV[ 1024, 2048)
核组 2   Q[32,48) × KV[0,32768)     ...
核组 3～31 没有 Query 块             核组 31   Q[0,48) × KV[31744,32768)
```

B8S6 的分页边界依次为 `(0,0)、(0,8192)、(0,16384)、(0,24576)、(6,0)、…、(48,0)`。其中 `(6,0)` 表示下一个请求从第 6 行、逻辑列 0 开始。相同的 48 行，改变请求分组就会改变每行参与计算的核组数。

**核验范围。** 用本地 C++ 调用两个调度器的分块逻辑，分页版读入此前 950DT 记录的两个种子的调度边界。上述四个组合均覆盖全部 `48 × 64 = 3072` 个有效的行与 Split 组合，每个恰好一次。领到任务的核组数描述并行度，实际时延还受访存、页表处理和负载均衡影响。本次未重新测量 NPU 时延。

分核源码见 [MQA 调度器](../deep_gemm/include/deep_gemm/scheduler/mqa_logits.hpp#L19-L55)、[PMQA 元数据](../deep_gemm/include/deep_gemm/paged_mqa_logits_metadata.hpp#L75-L129)、[PMQA 调度器](../deep_gemm/include/deep_gemm/scheduler/paged_mqa_logits.hpp#L59-L125)和[两个内核入口](../deep_gemm/include/deep_gemm/mqa_logits.hpp#L964-L1031)。有效输出的对照方法见[连续版测试](../tests/test_attention.py#L162-L175)和[分页版测试](../tests/test_attention.py#L394-L401)。
