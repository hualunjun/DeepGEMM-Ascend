# DeepSeek EP8 W4A4 接入与验证

本分支基于 `perf/w4a4-fp8-shared` 的 `4bcd7d3`。路由专家两层 W4A4，一个 W8A8 共享专家，无投影。沿用原来的权重变换、对称缓冲区布局及 MegaMoE 主接口。使用新分支后需重编译 Python 扩展，并重新捕获推理图。

## 输入准备

```python
import deep_gemm as dg

# 每个 EP rank 初始化一次。group 为已经初始化的 8 卡通信组。
buf = dg.SymmBuffer(
    group, 384, 32768, 6, 5120, 2304,
    num_shared_experts=1, mma_type="fp4xfp4+fp4xfp4", shared_w8a8=True,
)

# x 和 y 均为 BF16 [M, 5120]。路由 ID 和权重均为 [M, 6]。
# routed 和 shared 分别是沿用基线的两层变换后权重。
def forward(x, topk_idx, topk_weights, y, routed, shared, *, ep_max_tokens):
    buf.prepare_w4_inputs(x, topk_idx, topk_weights)
    dg.fp8_fp4_mega_moe(
        y, *routed, buf, *shared, activation="swiglu", activation_clamp=7.0,
        ep_max_tokens=ep_max_tokens,
    )
    return y
```

使用 `prepare_w4_inputs` 替代原来的 `prepare_fp4_fp8_inputs` 和两次路由拷贝。Gate 已直写路由缓冲区时可继续调用 `prepare_fp4_fp8_inputs`，符合下表条件的 M=96 输入会自动融合双量化。融合在单独的输入准备 kernel 中完成，FP4 的 scale_alg 为 0，FP8 为 1。如果模型使用其他量化算法，应沿用原接口和对应的 scale_alg。

当每卡 M 为 1～8192，输入连续、专家 ID 为连续 int64、路由权重为连续 FP32 且存储格式满足要求时，单次启动完成双量化和路由拷贝。非连续输入、int32 ID、BF16 路由权重、大于 8192 行等情况走原有量化和拷贝。缓冲区容量要覆盖实际 M。路由输入应独立于目标缓冲区。每个路由搬运核按 512 行循环搬运，最多占用两个 AIV。该范围仅适用于输入准备，主核的 low_latency 限制保持不变。

## 调度

### D1 + P3 双模板

使用上面的 `ep_max_tokens` 接入。它是**本次调用中 EP 组内最大的输入行数**，所有 rank 必须传入相同的 Python 整数，不能超过注册容量。输入等长时直接传 `x.size(0)`。不等长时由调度器提供最大值，不能让每张卡独立选择低延迟模式。接口不执行额外的跨卡同步。使用图捕获时，选择和当前调度一致的图。

| EP 组最大 M | 主核 | 行为 |
|---|---|---|
| ≤ 1864 | D1 低延迟 | AIC 直读路由 FP4 权重，按行回传。每个 token 的有效专家 ID 必须互不重复 |
| > 1864 | P3 高吞吐 | AIV0 预取输入并与权重搬运交错，Linear1 默认前瞻 4 块，AIV1 加深 BF16 回传队列 |

此选项限 EP8、384 专家、Top-6、H=5120、I=2304、两层 W4A4、一个 W8A8 共享专家、BF16 输出且不融合 RMSNorm。保持注册容量与环境变量不变，启动时可用 96 和 2048 各预热一次主核。输入准备单独计数。若服务还使用 8192 以上的 CANN 输入量化路径，也应预热对应调用。

### 兼容原调用

`ep_max_tokens` 与显式 `low_latency=True/False` 互斥。不传 `ep_max_tokens` 时，所有 rank 仍须传相同的 `low_latency`。默认按注册配置选择，该规格每卡 48 个专家默认走高吞吐。显式低延迟最多支持 4096 行，每个 token 的有效专家不得重复。上述规格低延迟本地 M ≤ 1864 走直读，高吞吐本地 M > 1864 使用预取。其他组合保留备用调度，不能保证只编译两个主核。其他模型规格不切换到双模板。

## 回归

在已配置的昇腾环境中使用 `torchrun --standalone --nproc-per-node=8 tests/test_deepseek_w4a4_ep8.py`。测试以 CANN 动态量化校验数据和 scale，并用同输入的不同调度和分块结果对拍，覆盖非连续输入、屏蔽路由、热点、空专家卡和不同 rank 跨越切换边界。性能比较应固定图模式、权重、有效路由与输入，计入准备和主核，强均与偏载分别统计。

## Graph96、4K 和 8K 实验

无需设置环境变量即可使用 M96 双量化、4K native pull 和 8K 前瞻 4。将 `DG_W4_DUAL_QUANT` 或 `DG_PREFILL_NATIVE_4K` 显式设为 `0` 可分别关闭对应优化。所有 rank 在创建缓冲区和捕获图以前设置同一组环境变量，切换方案后重新捕获。

| 环境变量 | 生效条件 | 行为 |
|---|---|---|
| `DG_W4_DUAL_QUANT=1` | DeepSeek EP8 的 `prepare_fp4_fp8_inputs(x)`，1～8192 行，默认两个 scale 算法，普通连续存储 | 一个 kernel 写两种量化值和 scale，Gate 持有的路由缓冲区不参与调用 |
| `DG_W4_DUAL_QUANT=m96` | 同上，仅每卡恰好 96 行 | 供 Graph96 与 Prefill 共用进程时按行数选择双量化 |
| `DG_PREFILL_NATIVE_4K=1` | 调度 M 恰好为 4096 且满足预取条件 | 使用 native pull，并关闭原 shared Linear1 与 dispatch 的重叠策略 |
| `DG_PREFILL_LOOKAHEAD_8K=2/4/6` | 调度 M 恰好为 8192 且启用 native pull | 设置 Linear1 前瞻的 M 块数，默认 4 |

在已编译的设备环境执行 `torchrun --standalone --nproc-per-node=8 tests/bench_deepseek_ep8_ab.py safe`。脚本使用 4096/8192 注册容量，对每种候选逐位检查输出，Safe 同时对拍两种量化数据及 scale。计时为 8 卡图重放的最慢 rank，包含输入准备和主核。单算子脚本不包含 Gate、排队或其他模型层，整模型性能需使用 DeepInfer 正式窗口复核。
