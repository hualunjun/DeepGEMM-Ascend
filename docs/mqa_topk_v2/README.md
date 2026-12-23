# 稠密 Prefill MQA + TopK · 相对索引

[模型实测](validation.md) · [TTFT 与索引顺序](ttft-and-order.md) · [历史 FullQ 和混合索引对照](history/README.md)

本页对应 [DeepGEMM-Ascend 的 qli-qqy-final](https://github.com/hualunjun/DeepGEMM-Ascend/commit/6bdf2f39dfbca5862dc6ec173a17e5c460864bd9) 和 [Ascend-Cloud-CI 的 qli-qqy](https://github.com/hualunjun/Ascend-Cloud-CI/commit/775eccf252bbf02ce9eca079bcf93c613a8b2a98)。所有稠密 Prefill 层均使用相对 token ID。模型在调用结束后统一加回起点。支持两种 ABI 的扩展会收到显式的 `return_global_indices=False`，旧扩展仍沿用默认相对输出。

## 输入、选分与输出

本次局部索引补丁仅调整 Dense 双输出在临界同分时选取成员的顺序。Top512 token 和候选块均优先取靠前的局部位置，非空行末块仍必选。全局和 Paged 的并列规则保留。下方历史模型数据采自改动前。详见 [Golden 规则](golden.md) 和[本次对照](local_ties.md)。

MXFP4 输入采用 E2M1 数据和 E8M0 缩放。Q 的存储形状为 [Q, 32, 64]，K 为 [packed_K, 64]，每字节保存两个元素。Q 和 K 的逻辑宽度均为 128。每个 32 元素组有一个缩放值，两个缩放合为一个 int16。权重为 BF16 [Q, 32]，起止为连续 int32 [Q]。每个位置的得分是 32 个头的点积经 ReLU 后再乘对应权重并求和。选择使用 BF16 得分。

对每一行，调用方必须满足 `0 <= ks[i] <= ke[i] <= packed_K` 和 `ke[i]-ks[i] <= max_seqlen_k`。每行上限包括运行时预留，不能把模型的 131088 截成 131072。传入的是每行的容量约束，拼接张量本身可以更长。

| 输出 | 语义 |
|---|---|
| token [Q, 512] | 有效 token 是行内位置，无效项为 `INT32_MAX`。模型先捕获填充掩码，再加回各行的 `ks[i]`，最后将填充位置改写为 `-1`。有效索引按位置升序写回。 |
| 可选候选块 [Q, Kblocks] | int32 行内块编号，以 ks 为块零的起点，不加偏移，填充 -1。块长 8 或 16，输出宽度为 8 的倍数且不超过 4096。取块最大分数，强制保留非空行的最后一块。 |

```python
# q、kv 分别是数据和 scale 构成的二元组。reserve 为模型传入的实际单行上限。
tokens = deep_gemm.fp8_fp4_mqa_logits_topk(
    q, kv, weights, ks, ke, max_seqlen_k=reserve, topk=512,
    return_global_indices=False,
)
blocks = torch.empty((weights.size(0), 2048), device=weights.device, dtype=torch.int32)
source_tokens = deep_gemm.fp8_fp4_mqa_logits_topk(
    q, kv, weights, ks, ke, max_seqlen_k=reserve, topk=512,
    candidate_blocks=blocks, candidate_block_size=8, return_global_indices=False,
)
```

## 计算流与容量

上一版以拼接 K 的物理长度选择相对路径。多个请求共用一个 K 时，总长可能超过 131072，单行可见范围却远小于它。设备端只为一行的选择状态申请空间。本次把容量、Scale 布局以及是否加回 token 偏移拆成独立参数，允许相对索引复用已有的有界计算模板。无需从设备回读每行长度，也不把实际可见区间截断到某个输入长度。

```mermaid
flowchart LR
    A["Q、K、Scale、可见区间"] --> B["按行组调度"]
    B --> C["Cube MXFP4 点积"]
    C --> D["Vector ReLU、乘权重、归约"]
    D --> E["在线选择 Top512"]
    D --> F["候选源层按块取最大值"]
    F --> G["末块优先并选候选块"]
    E --> H["输出相对 token ID"]
    G --> I["输出局部块号"]
```

- [宿主接口](../../csrc/apis/attention.hpp) 只给候选路径和已启用的全局路径开放连续行主序 scale 直读。输入不连续时沿用 MN-major 预处理。普通相对路径的计算分块及 scale 处理保持原样。
- [JIT 选档](../../csrc/jit_kernels/mqa_logits.hpp) 在相对双输出下取合法行上限与物理 K 的较小值。物理 K ≤ 16384 且所有块均能放入候选输出时，沿用小序列整行缓存。其余按 65536、131072、131088 分档，超过上限走通用相对模板。全局模式按声明的行上限选取在线模板。本分支保留原有全局接口的 131072 上限，稠密相对输出不受该全局开关影响。输出候选块时，超过 131088 的单行仍可使用原通用模板，前提是满足最多 32768 个块的约束。
- [候选核](../../deep_gemm/include/deep_gemm/mqa_logits.hpp) 常规每组 4 行。每行 32 头，长序列有界模板一次处理 2 行，Cube 逻辑 M/N/K 为 64/512/128。Q、KV 在 L1 分别有 2、4 个阶段，L0A 复用 Q，L0B 通过容量检查后使用两个槽。两个累加缓冲区交替供 Vector 取数，每组权重加载一次。使用现有 MXFP4 Cube 与 Vector 融合流水，各组独立处理，无额外跨卡归约。
- 131088 个 token 以 8 个为一块需要 16386 个槽，按 256 对齐到 16640。以 16 个为一块需要 8193 个槽，对齐到 8448。编译期检查每个 Vector 核的分数区、选择区和打包区合计不超 248 KiB。仅缓冲区容量对齐，最后一块与有效区由真实行长决定。
- [尾部调度](../../deep_gemm/include/deep_gemm/scheduler/mqa_logits.hpp) 适用于长序列有界双输出。32 核一轮 128 行，尾部只有 1～32 行时逐行分发，并错开半轮核号。Q 为 135、268、269 时尾数分别是 7、12、13，避免少数核同时扫描相邻请求的联合区间。短缓存和分页维持原调度。
- [索引打包](../../deep_gemm/include/deep_gemm/online_select.hpp) 保持长行索引的高低位，直到写回时才决定是否加起点。块号不经过 token 偏移处理。仅当请求全局模式时，内核写回的 token 填充为 -1。

## 代码定位

| 文件 | 入口与职责 |
|---|---|
| [attention.hpp](../../csrc/apis/attention.hpp) | `mqa_logits_forward` 检查输出约束。只有双输出或显式全局请求才会走候选内核，普通相对请求仍调用 `launch_mqa_logits`。 |
| [JIT](../../csrc/jit_kernels/mqa_logits.hpp) | `launch_mqa_candidate_topk` 将容量、块长、索引模式和 Scale 布局写入模板参数。分页的 page_size 非零，跳过稠密选档。 |
| [设备核](../../deep_gemm/include/deep_gemm/mqa_logits.hpp) | `run_mqa_candidate_topk` 选择调度、短缓存和在线选择，`mqa_logits_core_impl` 管理缓冲区与 Cube、Vector 流水。 |
| [候选选择](../../deep_gemm/include/deep_gemm/mqa_candidates.hpp) | 记录块内最大值及局部位置，选出候选并升序输出。 |
| [算子回归](../../tests/test_dense_qli_bounds.py) | 用同一输入先计算未融合 BF16 分数，检查 Top512、边界和块号。 |

## 验证

按仓库构建说明初始化子模块并编译扩展。CANN 9.3 的 SYRK workspace 查询多一个 cubeMathType 参数，构建时按可调用签名选择，旧版仍使用原调用。此处不替换 SYRK、MoE 或分页内核。

```bash
python3 tests/test_dense_qli_bounds.py
python3 tests/golden_mqa_topk.py --device npu --s1 9 --s2 8193 --start 70003
```

[Golden 校验指南](golden.md) · [CPU 逐行说明](golden_cpu.md) · [未融合 NPU 逐行说明](golden_npu.md) · [QBMM 小算子逐行说明](golden_npu_basic.md) · [实测记录](golden_validation.md) · [边界测试](../../tests/test_dense_qli_bounds.py) · [模型接入](https://github.com/hualunjun/Ascend-Cloud-CI/blob/qli-qqy-comment/doc/qli-fullq.md)。见 [模型对照与逐形状结果](validation.md)。
