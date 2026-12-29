# MegaMoE 模型接入指南 · perf/w4a4-fp8-shared

适用于 [DeepGEMM-Ascend · 4bcd7d3](https://github.com/hualunjun/DeepGEMM-Ascend/tree/4bcd7d30db43372716489ddb557fe202878324d3)。本文以两层均为 W4A4 的路由专家和一个 W8A8 共享专家为例。模型侧参考带有 `DEEPINFER_ENABLE_MEGA_MOE_W4A4` 开关的 DeepInfer 版本（`62b3586`）。其他推理框架可以直接使用第 3 节的 Python 接口。

## Decode 和 Prefill 在哪里量化

**两个阶段都在 MegaMoE 主核启动前完成 BF16 输入双量化。** 模型将同一份 BF16 隐状态交给 Gate 和输入量化算子。主核读取已量化的两路数据，在第一层 GEMM 之后执行 SwiGLU 和第二层输入量化，最后合并路由专家与共享专家的输出。

| 操作 | Decode | Prefill |
|---|---|---|
| L1 输入，BF16 → 路由 MXFP4、共享 MXFP8 | 主核外，调用 `prepare_fp4_fp8_inputs` | 主核外，调用 `prepare_fp4_fp8_inputs` |
| L2 输入，SwiGLU 后量化 | 主核内，执行 `vf_swiglu_quant` | 主核内，执行 `vf_swiglu_quant` |
| DeepInfer 传给主核的 `low_latency` | `True`，强制低延迟模板 | 省略，默认 `None`，由 JIT 选择 |

在 DeepInfer 的 `DeepseekMoE.mega_moe_forward` 中，`is_prompt` 只影响传给主核的调度参数。`4bcd7d3` 的 [Python 接口](../deep_gemm/mega/inference.py#L205) 没有 `bf16_inputs` 参数。即使 Prefill 传 `low_latency=False`，也必须先准备输入。可对照 [主核读取 L1 数据和 scale](../deep_gemm/include/deep_gemm/mega_moe.hpp#L621) 及 [SwiGLU 后的 L2 输入量化](../deep_gemm/include/deep_gemm/mega_moe.hpp#L1097)。

## 选择接入入口

| 要做的事 | 从这里开始 |
|---|---|
| 启动带权重的整模推理 | DeepInfer 的 `examples/offline_inference.py` 调用 `create_llm` 和 `llm.generate` |
| 看模型如何接入算子 | DeepInfer 的 `deepinfer/model_executor/models/v4_modules/mlp.py` 中的 `DeepseekMoE.mega_moe_forward` |
| 在其他框架接入同一层 | [SymmBuffer 和 Python 接口](../deep_gemm/mega/inference.py#L18) 与下文示例 |
| 不加载模型，单独验证算子 | [MegaMoECase](../tests/test_mega_moe.py#L88) 与末节命令 |

## 1. 在 DeepInfer 启用 W4A4

**先核对实际导入的包。** DeepInfer 示例版本的 `scripts/build_vendor.sh` 构建子模块 `vendor/DeepGEMM-Ascend`。该版本固定的提交 `fd5d22d` 缺少 `prepare_fp4_fp8_inputs`。如果推理进程仍然导入这个版本，打开 W4A4 开关后模型初始化会失败。

以下示例假设单机 8 张 Ascend 950，已配置好 [DeepGEMM 构建依赖](../README.md#requirements)。跑整模还需按 DeepInfer 的构建说明准备 Linux、Python 3.12、CANN、torch_npu 及模型依赖，并在构建和运行 DeepInfer 时设置 `DEEPINFER_ACCELERATOR=ascend`。

### 安装本分支

在本分支的仓库根目录执行以下命令。这里用独立的临时目录安装，保留原环境中的版本。后续命令在同一个终端中执行。

```bash
DG="$(git rev-parse --show-toplevel)"
git -C "$DG" branch --show-current  # perf/w4a4-fp8-shared
git -C "$DG" submodule update --init --recursive
DG_PKG="$(mktemp -d)"
python -m pip install --no-build-isolation --no-deps --target "$DG_PKG" "$DG"
export PYTHONPATH="$DG_PKG${PYTHONPATH:+:$PYTHONPATH}"
```

### 检查接口并启动整模

将 `DI` 和 `MODEL` 分别改为 DeepInfer 仓库及本地 HF 权重目录的绝对路径。先切换到 DeepInfer 目录再检查导入路径，避免当前目录中的源码遮蔽已构建的扩展。只验证单算子时可跳到第 4 节。

```bash
DI=/path/to/DeepInfer
MODEL=/path/to/DeepSeek-V4.1-Flash-1017
cd "$DI"
export DEEPINFER_ACCELERATOR=ascend
export DEEPINFER_ENABLE_MEGA_MOE_W4A4=1
python - <<'PY'
import deep_gemm as dg
print(dg.__file__, dg._C.__file__)
assert hasattr(dg.SymmBuffer, "prepare_fp4_fp8_inputs")
assert hasattr(dg._C, "_dynamic_mx_quant_into")
PY
python examples/offline_inference.py --ep 8 --model_name "$MODEL"
```

检查两个模块的路径是否都指向目标安装目录。首层出现 `DeepMegaMoE W4A4 enabled, routed=fp4xfp4+fp4xfp4, shared=W8A8` 表示选中了该配置。脚本随后使用内置样例生成文本并打印 `decode_ppl`。该日志只确认选路，完整执行还应看生成结果和退出状态。

开关由 DeepInfer 的 `deepinfer/environ.py` 读取，默认关闭。`deepinfer/hugging_face/config.py` 从 `quant_method="fp8"`、`expert_dtype="fp4"` 得到 `fp8_mlp=True`、`mxfp4=True`。`DeepseekMoE` 在 NPU 上检查原有 `fp8xfp4` 路径、一个 FP8 共享专家及双量化接口，再切到双层 W4A4。因此仍要保留配置中的 `fp8_mlp=True`。

## 2. 一层 MoE 怎么执行

### 模型初始化

下列文件名相对于 DeepInfer 的 `deepinfer/` 目录。

| 步骤 | 文件与入口 | 操作 |
|---|---|---|
| 加载专家 | `hugging_face/weights.py` 的 `_load_expert_params` | 按物理专家映射读取本卡分片，将 `w1` 和 `w3` 按 gate、up 顺序拼为 L1，`w2` 作为 L2 |
| 重排权重 | `model_executor/models/v4_modules/mlp.py` 的 `post_load_weights` | 分别对路由和共享权重调用 `transform_weights_for_mega_moe`，两次均传入同一 `mma_type` |
| 分配缓冲区 | `model_executor/models/deepseek.py` 的 `allocate_userbuffer` | 为各层申请缓冲区 |
| 复用缓冲区 | `model_executor/parallel_utils/userbuffer.py` 的 `allocate_sym_buffer` | 按规格复用缓冲区，为该模式设置 `shared_w8a8=True` |

### 每次前向

`DeepseekDecoderLayer.forward` 在 Attention 后执行 `ffn_norm_and_route`，再调用 `self.mlp`。W4A4 路径保留归一化后的 BF16 输入，接着执行以下步骤。

1. **路由**。该分支没有导出 `mega_mhc_gate`，所以示例模型的 `gate_ready=False`。常规推理中 `gate_forward` 调用 [bf16_mega_gate](../csrc/apis/mega_gate.hpp#L20)，通过 `out=(buf.topk_idx[:M], buf.topk_weights[:M])` 直接写入路由结果。Gate 使用 `sqrtsoftplus`，接收模型的缩放系数、偏置、掩码及专家负载均衡（EPLB）映射。共享专家独立计算，不占 Top-K 的名额。
2. **量化**。[prepare_fp4_fp8_inputs](../deep_gemm/mega/inference.py#L85) 从同一个 BF16 张量调用两次 [DynamicMxQuantV3](../csrc/apis/aclnn.hpp#L54)。默认 FP4 的 `scale_alg=0`，FP8 的 `scale_alg=1`。只写两路激活和各自的 scale，保留已写好的路由。
3. **计算和回写**。[fp8_fp4_mega_moe](../deep_gemm/mega/inference.py#L205) 从缓冲区读输入，执行 EP dispatch、gate/up、SwiGLU、路由加权与中间量化、down、combine，并合入本地共享专家。函数原地写入 `y`，返回值为 `None`。上层直接返回 `y`，无须再加一次共享输出或路由权重。

底层可从 [C++ 参数校验](../csrc/apis/mega_moe.hpp#L155) 追到 [JIT 选型](../csrc/jit_kernels/mega_moe.hpp#L25) 和 [mega_moe_impl](../deep_gemm/include/deep_gemm/mega_moe.hpp#L1294)。[非融合参考实现](../tests/mega_moe_reference.py#L19) 可核对路由权重乘在中间量化之前这一细节。

## 3. 直接调用 Python 接口

下面展示模型已有 [HCCL 专家并行组](../deep_gemm/testing/envs.py#L28)、量化权重和 Top-K 结果时的接法。模型初始化时建立缓冲区，每层权重重排一次。所有 rank 应按相同顺序申请和使用缓冲区。同一缓冲区只供串行调用复用。

```python
import torch
import deep_gemm as dg

MMA = "fp4xfp4+fp4xfp4"

def make_buffer(group, E, capacity, K, H, I):
    return dg.SymmBuffer(
        group, E, capacity, K, H, I,
        num_shared_experts=1, mma_type=MMA, shared_w8a8=True,
    )

def pack_layer(r1, r2, s1, s2):
    # 每个入参都是已经量化好的 (weight, scale) 元组
    routed = dg.transform_weights_for_mega_moe(r1, r2, mma_type=MMA)
    shared = dg.transform_weights_for_mega_moe(s1, s2, mma_type=MMA)
    return routed, shared

def forward(x_bf16, ids, probs, buf, packed, *, is_prompt, clamp, stats=None):
    (r1, r2), (s1, s2) = packed
    m = x_bf16.size(0)
    # 如果 Gate 已通过 out= 直接写入相同的切片，可省去这两次复制
    buf.topk_idx[:m].copy_(ids)
    buf.topk_weights[:m].copy_(probs)
    # Decode、Prefill 都在主核外准备 L1 的两路输入
    buf.prepare_fp4_fp8_inputs(x_bf16)
    y = x_bf16.new_empty((m, buf.hidden), dtype=torch.bfloat16)
    dg.fp8_fp4_mega_moe(
        y, r1, r2, buf, shared_l1_weights=s1, shared_l2_weights=s2,
        cumulative_local_expert_recv_stats=stats,
        activation_clamp=clamp, low_latency=None if is_prompt else True,
    )
    return y
```

例如，以下代码使用 EP8、384 个物理路由专家、Top-6、H=5120、I=2304。假定已有 HCCL 组 `ep_group`、四组量化权重及两批数据。第二次调用会覆盖缓冲区内的输入和路由，两次的输出各自独立。

```python
buf = make_buffer(ep_group, E=384, capacity=8192, K=6, H=5120, I=2304)
packed = pack_layer(routed_l1, routed_l2, shared_l1, shared_l2)

y_prefill = forward(x_prefill, ids_prefill, probs_prefill, buf, packed,
                    is_prompt=True, clamp=swiglu_clamp_value)
y_decode = forward(x_decode, ids_decode, probs_decode, buf, packed,
                   is_prompt=False, clamp=swiglu_clamp_value)
```

模型退出时，在所有 rank 完成最后一次使用后调用 `buf.destroy()`。注册的显存由进程内存池管理，`destroy()` 释放当前持有的引用。若使用 DeepInfer 自带的 `userbuffer`，由其统一管理生命周期。

### 形状和数据类型

- `M` 是本卡实际 token 数，由 `y.size(0)` 决定，不能超过注册容量。输入和权重在当前 NPU。输出为连续的 `[M,H]`，DeepInfer 使用 BF16，算子也支持 FP32。
- `E` 是全组物理路由专家总数，含 EPLB 副本，不含共享专家。每卡 `L = E / EP` 个。比如 384 个逻辑专家加 32 个副本、EP8 时，`E=416`、`L=52`。不加副本时分别为 384、48。可选的 `stats` 是本卡 `int32[L]` 累加计数。
- `K` 为 Top-K，`ids` 和 `probs` 均为 `[M,K]`，分别使用 int64 和 FP32。ID 是全组物理编号，`-1` 表示忽略。使用模型已归一化和缩放的最终权重。
- `H` 是隐藏维度，`I` 是单专家中间维度。此提交要求 `H` 为 512 的倍数，`I ≥ 512` 且为 256 的倍数。仅支持 `swiglu`、`fast_math=True`、`recipe=(1,1,32)`。激活截断值来自模型，算子默认不截断。

下表使用一个共享专家。权重列出的是 [transform_weights_for_mega_moe](../deep_gemm/mega/inference.py#L173) **之前**的存储形状。该函数重排已量化数据，不能直接传普通 BF16 权重。每 32 个值对应一个 UE8M0 scale，每两个相邻 scale 打包成一个 int16。

| 张量 | 数据形状 | 数据类型 | scale 形状，int16 |
|---|---|---|---|
| 路由 L1，gate + up | `[L,2I,H/2]` | int8 打包 FP4 | `[L,2I,H/64]` |
| 路由 L2，down | `[L,H,I/2]` | int8 打包 FP4 | `[L,H,I/64]` |
| 共享 L1，gate + up | `[2I,H]` | float8_e4m3fn | `[2I,H/64]` |
| 共享 L2，down | `[H,I]` | float8_e4m3fn | `[H,I/64]` |
| 路由输入 `buf.x[:M]` | `[M,H/2]` | int8 打包 FP4 | `buf.x_sf[:M]` 为 `[M,H/64]` |
| 共享输入 `buf.shared_l1_acts[:M]` | `[M,H]` | float8_e4m3fn | `buf.shared_l1_acts_sf[:M]` 为 `[M,H/64]` |

### 调度约束

- `low_latency=None` 时，JIT 按每卡注册容量、Top-K 和本地专家数选择模板。本地专家超过 16 个时自动选择常规模板。上例中每卡 48 个专家，Prefill 走常规模板。
- `low_latency=True` 要求每卡实际 token 数不超过 4096，单个 token 的有效专家 ID 不重复。
- `low_latency=False` 强制使用常规模板。所有 rank 要使用相同模式，不能按各卡本地 M 独立切换。

## 4. 使用合成数据验证 EP8

在已安装本分支的 Ascend 环境运行。`DG` 为本仓库根目录，脚本使用随机权重和路由，内部会拉起 8 个进程。

```bash
cd "$DG"
python tests/test_mega_moe.py --num-processes 8 \
  --hidden 5120 --intermediate-hidden 2304 \
  --num-experts 384 --num-topk 6 --num-shared-experts 1 \
  --mma-type fp4xfp4+fp4xfp4 --shared-w8a8 \
  --num-tokens 64 --num-correctness-tests 1 --skip-prof
```

预期输出 `PASS`。[测试](../tests/test_mega_moe.py#L244) 单独核对 BF16 双量化结果，再使用合成的两路输入及随机路由对比非融合参考实现。去掉 `--skip-prof` 可测主核，计时不含模型 Gate 和输入双量化。保留正确性检查时不要加 `--skip-baseline`。
