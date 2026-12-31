# M2 MegaMoE 接入指南（EP8）

模型侧调用 `deep_gemm.m2_mega_moe`，传入 BF16 隐状态、Top-12 专家 ID 和 13 列权重，得到 BF16 整层输出。算子内部完成路由降维、专家分发与计算、归并、升维和共享专家加权。BF16 模式下，路由和共享专家均使用 BF16。量化模式下，路由专家可选 W8A8、W4A8 或 W4A4，共享专家使用 W8A8。

## BF16 专家与 FP32 累加

本通路支持 M2 投影版 EP8 高吞吐模板。所有 rank 使用相同的 `mma_type`，设置 `m2_projected=True`、`low_latency=False`，升降维权重均为 BF16。默认激活为 SiTUGLU，两个 beta 均为 10。下方第 1～6 节的低延迟切换建议、量化步骤和性能数据仅适用于量化模式。

加载时准备连续 BF16 权重，无需量化因子。每卡路由 W1 和 W2 的形状为 `[64,3072,1536]` 和 `[64,1536,1536]`，共享 W1 和 W2 为 `[6144,3072]` 和 `[3072,3072]`。W1 沿输出通道依次存放 gate 和 up。降维矩阵为 `[3072,1536]`。若升维矩阵按 CANN 的 `[1536,3072]` 存放，加载时转置一次。

```python
import deep_gemm as dg

# 已在每卡绑定设备并初始化 HCCL，ep_group 包含 8 个 rank。
mma = "bf16xbf16+bf16xbf16"
buf = dg.SymmBuffer(ep_group, 512, 4096, 12, 1536, 1536, num_shared_experts=1,
                    mma_type=mma, m2_projected=True)
rw = dg.transform_weights_for_mega_moe(routed_w1, routed_w2, activation="situglu", mma_type=mma)
sw = dg.transform_weights_for_mega_moe(shared_w1, shared_w2, activation="situglu", mma_type=mma)
up_nt = up.t().contiguous()

# 每次推理，x 为 BF16 [M,3072]，ids 为整数 [M,12]，gates 为 FP32 或 BF16 [M,13]。
y = dg.m2_mega_moe(x, ids, gates, down, up_nt, *rw, *sw, buf,
                   low_latency=False, fused_input_prepare=True)
# 全部推理结束后，各 rank 同步并调用 buf.destroy()。
```

`fused_input_prepare=True` 让 DeepGEMM 将降维结果直接写入分发缓冲区，默认的 `False` 使用 `torch.mm`。共享专家读取原始输入。两个专家分支的 Linear1 和 Linear2 均用 BF16 乘法输入，沿 K 维使用 FP32 累加，结果写成 BF16。激活以 FP32 计算，转 BF16 后送入 Linear2。

可在 `m2_mega_moe` 调用中用 `bf16_situglu` 选择路由和共享专家的 SiTUGLU 实现。各 rank 选择相同版本，可复用已重排的权重和同一个 `SymmBuffer`。首次调用各版本时会分别 JIT 编译。

| 参数值 | 实现 |
| --- | --- |
| `"baseline"`（默认） | 原版，FP32 除法后做余数修正 |
| `"direct"`（A） | 仍使用 FP32 除法，省略余数修正，舍入可能变化 |
| `"lookup"`（B） | 在 UB 中按 BF16 编码预计算 gate 和 up 的 FP32 因子，保留除法修正，乘完两个因子才转 BF16 |

A、B 仅适用于 BF16 权重和 SiTUGLU。`situglu_betas` 中任一值不为 10 时自动回退到原版。SwiGLU 和量化路径请省略该参数。

版本 B 可用 `bf16_aiv0_share=0.25` 或 `0.5` 将 AIV1 的部分源卡归并任务移给 AIV0。默认值为 0，保留版本 B 的分工。设置非零值时须同时设置 `bf16_situglu="lookup"`，各 rank 使用相同参数。该分工仅在注册容量为 32768、每卡行数为 3840～8192、beta 为 (10, 10) 时启用。其他情况沿用原有分工。4096 和 8192 行的 EP8 实测中，0.25 的整层 P50 约降低 0.6%～1.3%，建议结合业务输入复测。

路由专家将未加权的 BF16 输出发回源卡。源卡按原始槽位跳过 ID 为 `-1` 的路由，用 FP32 逐项乘以 `gates[:, :12]` 并累加。归并完成后转 BF16，再做升维。将 BF16 升维输出与共享专家输出按下式合并。

```python
y = (routed_up.float() + gates[:, 12:13].float() * shared.float()).bfloat16()
```

使用独立的 PyTorch 参考逐专家核验。加上 `--check-rounding` 可用构造值检查两次矩阵乘和归并的累加精度、路由门控的位置及全屏蔽行。已加载 CANN 投影版算子和 OPP 时，加上 `--cann` 可对同一组输入和原始权重做三方对比。

```bash
torchrun --standalone --nproc-per-node=8 tests/test_m2_bf16_ep8.py --check-rounding
torchrun --standalone --nproc-per-node=8 tests/test_m2_bf16_ep8.py --cann --direct-down --cases 17 129 257 512 1024 4096
for mode in direct lookup; do
    torchrun --standalone --nproc-per-node=8 tests/test_m2_bf16_ep8.py --cann --direct-down --check-rounding \
        --bf16-situglu "$mode" --output-dir "m2-bf16-$mode" --cases 17 129 257 512 uneven
done
```

## 1. 怎么开关低延迟模板

**在每次调用 `m2_mega_moe` 时传 `low_latency`。** 切换模板可以复用同一个 `SymmBuffer` 和同一套权重。这里的 `M` 是本次每卡输入的行数 `x.shape[0]`，不含 Top-12 展开，也不对 8 卡求和。

| 调用参数 | 实际行为 | M2 EP8 使用建议 |
| --- | --- | --- |
| `low_latency=True` | 强制开启低延迟模板 | 小批量 decode。每卡最多 4096 行，每个 token 的有效专家 ID 必须互不重复 |
| `low_latency=False` | 关闭低延迟，强制使用高吞吐模板 | 大批量 decode 和 prefill。任一卡超过 4096 行时，全组都用此值 |
| `low_latency=None` 或省略 | 由底层根据注册容量和专家配置选择 | 本文的 512 专家、EP8 配置会选高吞吐，即使每卡只有 1 行 |

**为什么默认没有开启低延迟？** 自动选择要求每卡本地专家数和预估计算块数都不超过 16。这里每卡有 `512 / 8 = 64` 个路由专家，第一项就不满足。将注册容量从 32768 改成 4096 也不会自动开启低延迟。要指定模板，直接传 Python 布尔值。

### 模型侧如何选择

对本文的 M2 EP8 配置，建议在模型侧用**全组每卡最大行数不超过 1024** 作为 decode 开启低延迟的条件。1024 是部署示例的切换点，底层自动选择逻辑和 4096 行的硬上限均未改变。自定义 beta 或路由分布明显变化时，应使用业务输入复测。

| 本次各卡中最大的 M | 建议传值 | 依据 |
| --- | --- | --- |
| 1～512 | `True` | 在 128～512 的 12 个实测档位中，低延迟整层 P50 均低于高吞吐 |
| 513～1024 | `True` | 640、768、1024 三档各测了 3 组路由，低延迟 P50 分别低 5.29%、5.51%、2.91% |
| 1025～4096 | 先用 `False` | 两种模板都支持，本轮未测这一区间的性能 |
| 4097～注册容量 | `False` | 已超过低延迟模板上限，强制开启会触发断言 |

以上两种模板的时延数据来自此前的查表版本，使用 Ascend 950DT、注册容量 4096、默认 beta、BF16 升维和融合输入准备。每卡 512 行时，低延迟和高吞吐的整层 P50 分别为 368.13 和 394.71 µs。使用第 2 节的 32768 注册容量补测 128、256、384、512 行，低延迟也都更快，其中 512 行分别为 365.18 和 391.43 µs。

免查表 decode 基线使用相同的 M2 规格，在 Ascend 950DT EP8 上与 CANN 投影版比较整层时延。对每卡 1～1023 行中的 54 个重点档位，各测 6 个路由种子，每档的平均 P50 和 P95 均低于 CANN。P50 节省 0.93%～32.66%，其中 960 行的 P95 仅领先 0.06%。另用一个独立种子逐一测试 1～1023 行，1023 档 P50 均低于 CANN。

同一个 EP 组的所有 rank 必须采用相同的模板选择，并按相同顺序调用。某个 rank 本轮 `M=0` 时也要传空张量参与通信。若各卡行数不同，使用调度器已知的全组最大行数统一决策。只有在各卡行数相同时，才能直接用本卡 `x.shape[0]`。例如一张卡有 64 行、另一张卡有 512 行，按示例策略全组传 `True`。

如果调度器没有提供全组行数，接入调试时可以在图捕获之外用以下代码求最大值。它会额外引入一次集合通信和主机同步，性能敏感的 decode 建议直接复用调度器信息。

```python
# 在第 2 节建组后、每轮调用前，由所有 rank 一起执行
m = torch.tensor([hidden_states.shape[0]], device=hidden_states.device, dtype=torch.int32)
dist.all_reduce(m, op=dist.ReduceOp.MAX, group=ep_group)
ep_max_m = m.item()
```

## 2. 初始化通信缓冲区

先按模型选择路由精度，再创建通信缓冲区。`mma_type` 每项按激活 × 权重排列，前后两项分别对应 Linear1 和 Linear2。两层需选择同一类型。

| 路由精度 | `mma_type` | 降维后量化 | 激活后量化 | 共享专家 |
| --- | --- | --- | --- | --- |
| W8A8 | `fp8xfp8+fp8xfp8` | FP8 | FP8 | W8A8 |
| W4A8 | `fp8xfp4+fp8xfp4` | FP8 | FP8 | W8A8 |
| W4A4 | `fp4xfp4+fp4xfp4` | FP4 | FP4 | W8A8 |

在模型初始化阶段创建一次。以下示例假设单机 8 卡、每个进程绑定一张 NPU，整个进程组就是 EP 组。已初始化分布式环境的模型可直接使用现有的 HCCL EP 组，跳过设备绑定和建组。

```python
import os
import torch
import torch.distributed as dist
import torch_npu
import deep_gemm as dg

torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group(backend="hccl")
ep_group = dist.group.WORLD
assert ep_group.size() == 8

mma_type = "fp8xfp8+fp8xfp8"
sym_buffer = dg.SymmBuffer(
    group=ep_group,
    num_experts=512,
    num_max_tokens_per_rank=32768,
    num_topk=12,
    hidden=1536,
    intermediate_hidden=1536,
    num_shared_experts=1,
    mma_type=mma_type,
    activation="situglu",
    m2_projected=True,
)
```

- `num_max_tokens_per_rank` 是**每卡注册容量**。仅服务 4K 以内的请求时可填 4096，需要覆盖 32K 时填 32768。两种模板都要求本次 `M` 不超过该容量。
- `hidden=1536` 描述降维后的路由分支。原始输入和共享分支宽度均为 3072。
- 投影版要求一个共享专家，自动分配单独的 FP8 输入。省略 `shared_w8a8` 即可。每种路由精度使用对应的缓冲区和权重布局，切换时重新捕图。
- 各 rank 按相同顺序创建并复用缓冲区。同一个缓冲区包含可写临时数据，避免多个请求在不同流上并发覆盖。

## 3. 加载并转换权重

下表给出**转换前**本卡的权重布局。每个专家层传入一对 `(weight, scale)`，FP8 权重为 `torch.float8_e4m3fn`，FP4 权重用 `torch.int8` 存放每两个相邻 K 元素的 E2M1 编码，低四位存前一个。scale 为 `torch.int16`。沿 K 维每 32 个元素一个 UE8M0 scale，两个相邻 scale 打包为一个 INT16，所以 scale 的末维是 `K / 64`。

| 模型变量 | 权重 shape | 打包后的 scale shape |
| --- | --- | --- |
| `routed_w1` W8A8 | `[64, 3072, 1536]` | `[64, 3072, 24]` |
| `routed_w2` W8A8 | `[64, 1536, 1536]` | `[64, 1536, 24]` |
| `routed_w1` W4A8 / W4A4 | `[64, 3072, 768]` | `[64, 3072, 24]` |
| `routed_w2` W4A8 / W4A4 | `[64, 1536, 768]` | `[64, 1536, 24]` |
| `shared_w1` | `[6144, 3072]` | `[6144, 48]` |
| `shared_w2` | `[3072, 3072]` | `[3072, 48]` |

每个 EP rank 按全局 ID 顺序持有连续的 64 个路由专家。EP 组内第 `r` 个 rank 对应 ID `64*r` 到 `64*r+63`。两条分支的 Linear1 都沿输出通道按前半 gate、后半 up 排列，scale 顺序相同。共享权重没有前置的专家维。

在加载每层权重后执行一次转换，推理时复用结果。下面的 `*_w1`、`*_w2` 和 `*_scale` 由模型加载器提供，均位于当前 NPU。

```python
routed_l1, routed_l2 = dg.transform_weights_for_mega_moe(
    (routed_w1, routed_w1_scale),
    (routed_w2, routed_w2_scale),
    activation="situglu", mma_type=mma_type,
)
shared_l1, shared_l2 = dg.transform_weights_for_mega_moe(
    (shared_w1, shared_w1_scale),
    (shared_w2, shared_w2_scale),
    activation="situglu", mma_type="fp8xfp8+fp8xfp8",
)
```

W4A8 与 W4A4 需要分别转换路由权重。转换函数会处理 NZ 布局及 W4A8 解包所需的 scale 补偿，模型侧传原始 scale。

两个 BF16 投影矩阵直接传给整层接口。虽然 shape 都是 `[3072, 1536]`，但乘法方向不同。

| 参数 | 算子内部的等价计算 | 对接 PyTorch 权重时 |
| --- | --- | --- |
| `down_projection` | `x @ down_projection` | 若来自 `nn.Linear(3072, 1536)`，加载时取 `weight.T.contiguous()` |
| `up_projection` | `routed_out @ up_projection.T` | 若来自 `nn.Linear(1536, 3072)`，直接用 `weight` |

## 4. 每次 Forward 调用

所有张量和 `sym_buffer` 要在同一张 NPU 上。接口接收原始 BF16 输入，调用者无需提前量化输入或手动填写通信缓冲区。

| 参数 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| `x` | `[M, 3072]` | BF16 | 原始隐状态 |
| `topk_ids` | `[M, 12]` | INT32 / INT64 | 全局路由专家 ID，范围 0～511。`-1` 表示忽略对应路线 |
| `gates` | `[M, 13]` | FP32 / BF16 | 前 12 列与 ID 逐列对应，第 13 列是共享专家权重 |
| 返回值 | `[M, 3072]` | BF16 | 已完成升维和共享加权的整层输出 |

若模型的 `top12_prob` 已有 13 列，直接用 `gates = top12_prob`。若模型提供 12 列路由权重 `routed_prob` 和一个所有 token 共用的 Python 标量 `shared_weight`，则按下面的方式补齐最后一列。两种方式选一种。

```python
gates = torch.cat(
    (routed_prob, torch.full_like(routed_prob[:, :1], shared_weight)),
    dim=1,
)
```

以下调用使用本轮全组最大行数 `ep_max_m`，并假设每个 token 的有效专家 ID 互不重复。需要固定模板时，把 `use_low_latency` 直接设为 `True` 或 `False` 即可，不需要计算 `ep_max_m`。

```python
use_low_latency = ep_max_m <= 1024

output = dg.m2_mega_moe(
    x=hidden_states,
    topk_ids=top12_ids,
    gates=gates,
    down_projection=down_projection,
    up_projection=up_projection,
    l1_weights=routed_l1,
    l2_weights=routed_l2,
    shared_l1_weights=shared_l1,
    shared_l2_weights=shared_l2,
    sym_buffer=sym_buffer,
    low_latency=use_low_latency,
    fused_input_prepare=True,
    activation="situglu",
    situglu_betas=(10.0, 10.0),
)
```

- `low_latency` 控制专家计算和通信模板。`fused_input_prepare=True` 独立控制入口降维和量化融合，两种模板都能使用。启用时不要同时传 `shared_input_stream`。
- `low_latency_projection` 是可选的投影策略。省略或传 `None` 时沿用 `low_latency` 的原有行为，包括自动模式。传 `True` 时允许使用低延迟投影的分块和 BF16 升维融合策略，传 `False` 时使用高吞吐投影策略。这个参数只影响本地不足 1024 行的投影，不改变路由、共享专家、激活函数或跨卡通信模板。
- `activation` 可选 `"situglu"` 和 `"swiglu"`。投影版缓冲区默认使用 SiTUGLU，单次调用可以覆盖缓冲区的设置。SwiGLU 计算 `silu(gate) * up`，调用时省略 `situglu_betas`。切换激活可复用现有权重和缓冲区，各 rank 须一致，图模式需重新捕获。
- `situglu_betas=(gate_beta, up_beta)` 对路由和共享专家同时生效。两个值都要是有限正数，各 rank 传相同值。自定义 beta 走直接计算。下表的查表条件仅适用于 EP8、SiTUGLU 和默认值 `(10, 10)`。
- 每张卡按本地实际输入行数 M 选择低延迟模板内部的分工。切换到按目的卡回传后，发往同一卡的 BF16 结果按连续行发送。各 rank 仍须统一选择低延迟或高吞吐模板。

| 路由专家 | 低延迟模板查表 | 按目的卡回传 | 低延迟模板的 AIV0 分工 |
|---|---|---|---|
| W4A8 | M ≥ 4 | 4～1024 行 | 展开 FP4 权重，AIV1 负责激活和量化 |
| W4A4 | M ≥ 17 | 17～1024 行 | M ≥ 17 时每四个路由 Linear1 波次分担三个 |
| W8A8 | 直接计算 | 65～128 行 | M ≥ 65 时每四个路由 Linear1 波次分担三个 |

固定低延迟投影、单独试验高吞吐专家主核时，可将上面调用中的两个调度参数和入口开关设为以下组合。所有 rank 的 `low_latency` 必须相同。变更选项后需要重新捕获计算图。

```python
output = dg.m2_mega_moe(
    hidden_states, top12_ids, gates, down_projection, up_projection,
    routed_l1, routed_l2, shared_l1, shared_l2, sym_buffer,
    low_latency=False,             # 高吞吐专家主核
    low_latency_projection=True,   # 保留低延迟投影策略
    fused_input_prepare=True,
    activation="situglu",
    situglu_betas=(10.0, 10.0),
)
```

| 每卡本地 M | 显式开启低延迟投影时的变化 |
|---|---|
| 1～128 | 2～64 行允许融合 BF16 升维和共享加权，入口分块不变 |
| 129～383 | 允许融合 BF16 升维和共享加权 |
| 384～767 | 同时为融合入口启用 12 KiB 分组量化和 `128 × 256 × 256` 的降维分块 |
| 768～1023 | 同时为融合入口启用 12 KiB 分组量化和 `128 × 384 × 256` 的降维分块 |
| 1024 及以上 | 忽略该覆盖参数，保持原有投影策略 |

入口策略需要 `fused_input_prepare=True` 才生效。出口融合要求设备、BF16 权重和布局符合原有条件，无法融合时自动回退。MXFP8 升维不走 BF16 融合出口。这里的两项开关分别控制主核与投影，建议按业务形状对比整层 P50 和 P95 后再设置。

- W8A8 路由专家在 EP8 低延迟模板下，若本卡实际输入为 768～1024 行，Linear2 会沿 K 维分三段启动。每段 512 列的激活和量化因子就绪后即可开始计算。分段保留原有累加顺序，无需新增调用参数。共享专家、W4A4 和 W4A8 路由专家沿用原调度。
- 高吞吐模板下，EP8 注册容量至少 4096 行时，三种精度在默认 beta 下都能查表。W4A8 的 AIV0 在展开权重期间预取路由输入，AIV1 负责激活、量化和回传。W4A4 将路由输入缓冲从三级加深到五级。无需新增调用参数。
- 选用低延迟投影且使用 BF16 升维时，每卡 129～1023 行可以在升维 GEMM 内完成共享加权。再启用 `fused_input_prepare=True`，每卡 384～767 行的输入降维使用 `128 × 256 × 256` 分块，768～1023 行使用 `128 × 384 × 256` 分块，按 12 KiB 分组搬运并量化。
- 每卡 1024～4095 行时，前后投影的优化对两种模板都生效。启用 `fused_input_prepare=True` 后，32 核设备上的入口按 12 KiB 分组量化。出口使用连续 ND 布局的 BF16 升维权重时，可以在升维内完成共享加权。降维和升维分别根据输出列数与最后一轮的空闲核数选择 `128 × 256 × 256` 或 `128 × 384 × 256` 分块。无需更改 `low_latency` 或缓冲区注册容量。
- 路由权重在 Linear2 输入量化前乘入。共享权重在共享 Linear2 输出后乘入，再与升维结果相加。模型侧直接使用 `output`，避免重复加权或再次叠加共享专家。
- 使用 NPU Graph 时，在捕获前确定模板和 beta。切换时使用对应配置已经捕获的图，或重新捕获。重放旧图不会重新执行 Python 选择逻辑。

## 5. 按 CANN 投影版标准验证整层精度

W8A8 免查表 decode 基线在上述 54 档、6 个种子和 8 个 rank 上共验证 2592 份逐卡输出，与按 Top-12 槽位顺序累加的参考逐元素一致，通过 CANN 投影版精度门限。

算子版本 `77290b5` 在 Ascend 950DT EP8 上，按 Top-12 槽位顺序做 FP32 累加时，低延迟和高吞吐两种模板各通过 **2640/2640** 份逐卡输出。两种模板的输出完全相同，专家接收计数均正确。其他求和方式有少量元素超差，详见下表。

### 复测方法

安装当前分支并配置好单机 8 卡环境后，在仓库根目录运行[整层精度回归脚本](../tests/test_m2_projected_precision.py)。脚本生成输入和权重，无需模型检查点。

```bash
torchrun --standalone --nproc-per-node=8 tests/test_m2_projected_precision.py \
    --compare-orders --output-dir m2-precision
```

默认覆盖每卡 1～1024 行的 55 个档位，包含 63/64/65、127/128/129、255/256/257、511/512/513 和 1023/1024 等边界。6 个随机种子为 `127 542 983 741 1729 2503`。每组各卡行数相同，使用随机路由，12 个槽位全部有效。注册容量为 4096，ID 为 INT32，权重系数为 FP32，共享系数固定为 0.125。两条专家分支均用 W8A8，启用融合输入准备、BF16 降升维及 `situglu_betas=(10.0, 10.0)`。

可用 `--sizes 384 544 960 --seeds 741 1729` 缩小范围。每卡写入一个 `rank-<rank>.jsonl` 文件，每行对应一组 M 和种子。脚本先核对两种模板的输出完全相等，再用一份输出计算误差。`slot` 是验收项，任一逐卡输出未通过时脚本报错。`--compare-orders` 额外报告 `sum`、`expert`、`fp64` 三个对照项的超差数和位置，省略时只跑主参考。

### 参考计算和门限

参考计算使用 PyTorch 和 `torch_npu.npu_quant_matmul` 逐专家重算，不调用 MegaMoE 内核生成参考输出。路由权重在 Linear2 输入量化前乘入。每个 token 的 12 路 BF16 结果按 `topk_ids` 列号 0～11 放回原位，依次用 FP32 相加，最后转一次 BF16。升维输出为 BF16。最后按 `(projected.float() + shared.float() * gates[:, 12:13].float()).bfloat16()` 合入共享专家结果。

验收门限取自 CANN `ops-transformer@d64e4a3aa` 的 `mc2/mega_moe/tests/torch_extension/test_mega_moe_projected_a5.py` 中的 `check_dense_output`。CANN 投影版的参考计算在 Linear2 后加权，DeepGEMM 在 Linear2 输入量化前加权。因此这里采用 CANN 的判定条件，Golden 按 DeepGEMM 的计算顺序独立生成。

- 每个本地专家的接收计数必须与路由 ID 统计完全一致。输出和参考均为有限的 BF16 张量，形状为 `[M, 3072]`。
- 每个元素都要满足 `abs(actual - golden) <= 0.02 + 0.02 * abs(golden)`，不允许按比例忽略超差点。
- 每卡整层相对 RMS 必须满足 `sqrt(mean((actual - golden)²) / mean(golden²)) <= 0.01`。

### 同一批输出更换求和方式的结果

55 档 × 6 个种子 × 8 卡，共 2640 份输出、3,257,155,584 个 BF16 元素。两种模板只计一次。下表仅改变参考计算中 12 路结果的求和顺序或精度，所有门限保持一致。

| 参考计算的归并方式 | 通过的逐卡输出 | 不同元素数 | 超差元素数 | 最大绝对差 | 最大相对 RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| **按 Top-12 槽位依次累加 FP32（验收）** | **2640/2640** | **0** | **0** | **0** | **0%** |
| 原测试的 `sum(dim=1)` | 2637/2640 | 1666 | 3 | 0.125 | 0.0056655% |
| 按全局专家 ID 升序累加 FP32 | 2638/2640 | 1463 | 2 | 0.125 | 0.0056655% |
| 仅归并改用 CPU FP64 再转 BF16 | 2639/2640 | 1381 | 1 | 0.125 | 0.0061819% |

原 `sum(dim=1)` 参考的 3 个超差点如下。rank、token 和输出列均从 0 开始。按专家 ID 累加时后两处仍超差，CPU FP64 归并时仅最后一处超差。

| 每卡 M | 种子 | rank | token | 输出列 | 实测 | 原参考 | 绝对差 | 允许误差 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 384 | 1729 | 3 | 43 | 2446 | -0.515625 | -0.484375 | 0.03125 | 0.0296875 |
| 544 | 741 | 4 | 168 | 462 | -0.328125 | -0.359375 | 0.03125 | 0.0271875 |
| 960 | 1729 | 5 | 387 | 207 | -0.468750 | -0.437500 | 0.03125 | 0.0287500 |

以第一处为例，归并通道 714 的结果接近相邻 BF16 数的中点。两种 FP32 求和顺序转回 BF16 后分别为 2.734375 和 2.75。升维后对应输出列分别为 -4.1875 和 -4.15625，再加上相同的共享项 3.671875，最终差值 0.03125 超过该元素的容差。对上述三组输入回放优化前的 `982285a`，两版的 24 对逐卡输出完全相同。本次验收只覆盖上述输入、配置和指定的归并顺序。

## 6. 补充边界测试与释放资源

原有[投影版测试脚本](../tests/test_m2_projected_moe.py)可补测屏蔽路由、单独的共享和路由分支，以及 4096 行上限两侧的行为。它使用归一化平方误差小于 `5e-6` 的检查，与第 5 节的 CANN 逐元素和相对 RMS 验收分开统计。

```bash
torchrun --standalone --nproc-per-node=8 tests/test_m2_projected_moe.py \
    --task precision --bf16-up --fused-inputs --betas 10 10 \
    --sizes 1 64 256 512 4096 4097 --seeds 127 542 --output m2-precision.json
```

查看 `M2_PROJECTED` 日志或输出 JSON 的 `low` 字段。`true` 表示低延迟，`false` 表示高吞吐。脚本显式运行两种模板，超过 4096 行时只运行高吞吐。要在目标机器上比较时延，将 `--task precision` 改成 `--task perf`，并换一个输出文件名。

当所有使用该缓冲区的推理和图重放都完成后，可按以下顺序清理。若通信组由框架管理，交给框架销毁。已注册的缓冲区内存保留在进程池中，`destroy()` 释放当前对象持有的引用。

```python
torch.npu.synchronize()
dist.barrier(group=ep_group)
sym_buffer.destroy()
dist.destroy_process_group()  # 仅在本示例自行初始化且不再需要通信时调用
```

相关实现可查阅 [Python 接口与权重转换](../deep_gemm/mega/inference.py)、[模板选择逻辑](../csrc/jit_kernels/mega_moe.hpp)、[模板容量常量](../deep_gemm/include/deep_gemm/layout/mega_moe.hpp) 和 [EP8 测试脚本](../tests/test_m2_projected_moe.py)。

## 复测三种路由精度

在仓库根目录执行以下命令。精度脚本以每条路径自身的量化规则计算逐专家参考，按 Top-12 槽位顺序做 FP32 归并。可用 `--sample-rows 128` 限制每卡参考行数，省略时校验全部行。`--check-unfused` 额外检查融合入口与分步入口的整层结果。每卡超过 4096 行时仅测高吞吐模板。`--check-dispatch` 另用各卡行数不同、部分路由屏蔽、12 个热点专家和仅共享专家四个场景比对两种模板的输出与专家计数。

```bash
for mode in w8a8 w4a8 w4a4
do
    torchrun --standalone --nproc-per-node=8 tests/test_m2_projected_precision.py \
        --mode "$mode" --sizes 1 3 4 16 17 64 65 128 129 512 960 1023 1024 1025 1536 2048 2049 3072 4095 4096 4097 32768 --seeds 127 \
        --check-unfused --check-dispatch --check-projection --output-dir "precision-$mode"
done
torchrun --standalone --nproc-per-node=8 tests/bench_m2_projected_mma.py --output latency.jsonl
```

性能脚本按相同种子生成投影、共享专家、路由权重及输入，交替测量三条通路。每卡 1～1024 行显式选低延迟模板，更大档位选高吞吐模板。计时覆盖从 BF16 输入准备到 BF16 升维和共享加权的图回放，权重转换和首次编译在计时外。每个窗口取八卡中最慢的平均单次时延，单位为微秒。

### 对比低延迟主核和高吞吐主核使用相同投影时的表现

精度脚本加 `--check-projection` 后会同时检查两种交叉组合的整层输出和分发计数。性能脚本默认保留原有选型。加 `--hybrid-order` 后，脚本逐档交替运行低延迟主核和高吞吐主核，二者都用低延迟投影。反序复测对同一输入交换先后顺序。1024 行作为两套入口和出口策略已经相同的对照点。

```bash
for order in forward reverse
do
    torchrun --standalone --nproc-per-node=8 tests/bench_m2_projected_mma.py \
        --modes w8a8 w4a8 --sizes 832 864 896 928 960 992 1023 1024 \
        --seeds 127 542 983 741 1729 2503 --windows 160 \
        --hybrid-order "$order" --output "projection-$order.jsonl"
done
```

结果按 `mode`、`seed`、`m`、`low` 区分。配对模式中的 `low=true` 使用原低延迟路径，`low=false` 使用高吞吐主核并设置 `low_latency_projection=True`。脚本在计时窗口外核对两组输出。
