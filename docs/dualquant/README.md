# DeepInfer EP8 · Safe 分支 DualQuant 接入与性能对照

DeepSeek-V4.1-Flash-1017 · Ascend 950DT × 8 · 路由专家 W4A4 · 共享专家 W8A8

**Decode 推荐按 M96 开启，Prefill 建议关闭。** 本次 Graph96 测试中，Safe 开启融合双量化后，稳态吞吐提升 0.52%，每步输入量化累计耗时减少 46.84%。第 4、5 节分别列出 Decode 和 Prefill 的分支对照结果。

## 1　Safe 部署建议

|部署场景|DG_W4_DUAL_QUANT|使用说明|
|---|---|---|
|Decode 独立进程，Graph96|`m96`|推荐。仅在每卡输入恰好 96 行且满足内核条件时融合|
|Prefill 独立进程|`0`|推荐显式关闭，沿用两次普通量化|
|Prefill 和 Decode 共用进程|`m96`|按行数选择。若 Prefill 也可能出现 96 行，需分离进程或在框架中增加阶段判断|
|回退或对照实验|`0`|关闭融合，保持 W4A4 配置不变|

**Prefill 风险提示**　团队另行实测发现，Prefill 开启 DualQuant 会导致性能下降，建议关闭。本文的 Prefill 两组数据均未触发融合，无法用这两组数据估计开启后的降幅。不要将 `DG_W4_DUAL_QUANT=1` 作为全局默认值，该设置会尝试覆盖符合条件的 1～8,192 行输入。

## 2　Safe 分支的 Decode 接入步骤

### 确认版本并编译

本次使用 DeepGEMM-Ascend 的 `perf/deepseek-w4a4-safe-prefill` 分支，提交 `db498be3694157579a4c264a00cfd3aeaf5521e1`。该版本内置 DualQuant，默认使用 `m96`，无需额外补丁。

在已配置 CANN、PyTorch、torch_npu、编译器及子模块的 Safe 仓库根目录核对版本。如果已有该提交对应的编译产物，可跳过编译。服务进程应加载同一目录下的 Python 包和 C++ 扩展。

```bash
git rev-parse HEAD
```

```bash
python setup.py build_ext --inplace --force
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

### 接入 DeepInfer 的输入准备路径

本次使用 `deepinfer/model_executor/models/v4_modules/mlp.py` 中的 `_prepare_w4a4_inputs`。在 Gate 已写入 TopK 路由信息后、执行 Mega MoE 前，调用以下接口。已有该调用的 DeepInfer 无需重复添加。

```python
# sym_buffer 为当前层的 deep_gemm.SymmBuffer
sym_buffer.prepare_fp4_fp8_inputs(hidden_states_bf16)
```

该接口从同一份 BF16 输入生成路由专家的 FP4 数据、共享专家的 FP8 数据和各自的 scale，保留 Gate 已写入的路由信息。本次没有调用同时准备路由的 `prepare_w4_inputs`。接入后应避免在同一层再执行原来的两次量化。

### 设置开关并启动

分别在对应服务的启动脚本中配置。所有 Rank 保持一致，在创建 SymmBuffer 和捕获推理图之前生效。切换配置后重新启动进程并重新捕获图。

```bash
# Decode 启动脚本
export DEEPINFER_ENABLE_MEGA_MOE_W4A4=1
export DG_W4_DUAL_QUANT=m96
```

```bash
# Prefill 启动脚本，或 Decode 关闭融合的对照组
export DEEPINFER_ENABLE_MEGA_MOE_W4A4=1
export DG_W4_DUAL_QUANT=0
```

在实际服务的 Python 环境和工作目录中检查导入路径，然后沿用原有 DeepInfer 启动命令。

```bash
python - <<'PY'
import os, torch, torch_npu, deep_gemm as dg
print("Python package", dg.__file__)
print("C++ extension", dg._C.__file__)
print("DualQuant mode", os.environ.get("DG_W4_DUAL_QUANT"))
assert hasattr(dg.SymmBuffer, "prepare_fp4_fp8_inputs")
assert hasattr(dg._C, "_dual_quant")
PY
```

**命中条件**　本次为 EP8、384 个路由专家、TopK 6、1 个共享专家、隐藏维度 5,120、中间维度 2,304。两层路由权重均为 FP4，共享专家 W8A8。每卡 16 路，NextN 为 5，固定验证 16 × (5 + 1) = 96 个位置。输入为普通存储的连续 BF16 张量 [96, 5120]，FP4 和 FP8 的 scale 算法分别为 0 和 1。其他模型、并发或图规格需要重新验证。

## 3　如何确认融合生效

在 Rank 0 的 `kernel_details.csv` 中按名称搜索 `regular_dual_quant` 和 `DynamicMxQuant`。按完整迭代计数，先排除采样边界残留任务。以下次数仅适用于本次模型与负载。

|阶段与配置|每步融合量化|每步普通量化|判读|
|---|---:|---:|---|
|Decode，关闭|0|86|主模型 80 次，草稿模型 6 次|
|Decode，开启 m96|40|6|主模型每层由两次量化变为一次，草稿模型保持原路径|
|Prefill，本次测量|0|80|两分支均未命中融合|

若预期开启但仍看到 86 次普通量化，依次核对实际导入的扩展、各 Rank 环境变量、是否重新捕获图、输入行数和数据布局。如需回退，将所有 Rank 的 `DG_W4_DUAL_QUANT` 设为 `0`，重启并重新捕获图，再检查普通量化次数。

## 4　Decode 性能对照

以 Shared（`perf/w4a4-fp8-shared`，`a9e010e`）为性能基线。Shared 原提交不含 DualQuant，Decode 两列基线数据均来自同一份已移植双量化的测试构建。原版 Shared 仅用于第 5 节 Prefill 对照。

### 同一分支开启融合后能提升多少

|分支|关闭稳态吞吐|开启稳态吞吐|吞吐提升|每步量化累计耗时变化|
|---|---:|---:|---:|---:|
|Shared 移植版|8,624.57|8,671.78|+0.55%|446.02 → 225.70 µs（−49.40%）|
|Safe|8,629.78|8,674.84|+0.52%|432.95 → 230.15 µs（−46.84%）|

量化只占整网步时的一小部分。量化累计耗时减少约一半，整网稳态吞吐提升约 0.5%。设备任务可能重叠，不能将算子耗时差直接换算为整网收益。

### 两个分支采用相同设置时表现如何

|DualQuant|指标|Shared|Safe|Safe 相对变化|
|---|---|---:|---:|---:|
|均开启|稳态吞吐（Token/s）|8,671.78|8,674.84|+0.04%|
|均开启|稳态等效 TPOT（ms）|14.761|14.755|−0.04%|
|均开启|稳态步时 P99（ms）|23.433|23.388|−0.19%|
|均开启|正式吞吐（Token/s）|8,813.68|8,832.75|+0.22%|
|均开启|正式步时 P99（ms）|23.401|23.476|+0.32%|
|均关闭|稳态吞吐（Token/s）|8,624.57|8,629.78|+0.06%|
|均关闭|稳态等效 TPOT（ms）|14.841|14.832|−0.06%|
|均关闭|稳态步时 P99（ms）|23.556|23.439|−0.49%|
|均关闭|正式吞吐（Token/s）|8,772.06|8,797.27|+0.29%|
|均关闭|正式步时 P99（ms）|23.566|23.152|−1.76%|

各组正式窗口均输出 11,641 个 Token，草稿接受率为 10.315%，Graph96 命中 480/480。正式窗口仅 60 步，P99 对最慢两步敏感。两分支测试时段和轮次不同，当前数据不足以判定哪个分支的尾延迟更优。

## 5　Prefill 性能对照

**两组均未使用融合双量化。** Shared 使用原版，Safe 使用默认 m96，本次 Prefill 的主模型量化输入为 4,096 行或 135、268、269 行，均未命中 96 行。

|指标|Shared|Safe|Safe 相对变化|
|---|---:|---:|---:|
|实际吞吐（Token/s）|246,228.92|247,554.91|+0.54%|
|平均 TTFT（ms）|714.94|711.13|−0.53%|
|TTFT P50（ms）|397.12|395.01|−0.53%|
|TTFT P99（ms）|11,709.65|11,646.96|−0.54%|
|平均步时（ms）|133.079|132.367|−0.54%|
|主模型 Mega MoE（ms/步）|41.021|40.349|−1.64%|
|其中 4,096 行 Mega MoE（ms/步）|33.976|33.314|−1.95%|

Safe 每步 20 次 4,096 行 Mega MoE 累计节省约 0.66 ms，与平均步时缩短 0.71 ms 的方向一致。此处 0.54% 是分支间的吞吐差异，不能归为 DualQuant 收益。

## 6　复测口径与适用范围

|项目|测试条件|
|---|---|
|平台|单机，Ascend 950DT × 8，CANN 9.3.0 beta.1，DP8 / EP8 / TP1|
|负载均衡|强制均衡，EPLB 关闭。用于性能对照，实际业务路由需另测|
|Decode|每卡 16 路，共 128 路。缓存 65,536 Token，目标输出 1,024 Token。预热 32 步，正式第 33～92 步，稳态复核第 161～400 步|
|Decode 统计|吞吐按实际输出计，等效 TPOT 为 128,000 ÷ 总吞吐（ms）。步时按相邻两步各 Rank 最晚提交时间之差计算|
|Prefill|每请求输入 100,352 Token，缓存 97,536，新增 2,816，输出 1。预热 256 请求，正式 1,024 请求，吞吐仅计新增的 2,883,584 Token。TTFT 包含排队等待|
|Profiling|Rank 0，Decode 采第 125～129 步，Prefill 正式计时后另采 64 步，每步 4,096 个查询 Token|
|轮次|Shared Decode 使用同一份移植构建，按开、关、关、开的顺序测试，每种设置两轮取均值，P99 逐轮计算后平均。Safe Decode 每种配置一轮。Prefill 每分支一轮|

随附的 [EP8-summary.csv](EP8-summary.csv) 列出完整指标，[版本清单](versions.txt) 记录两个分支的基线提交。数据来自既有实验，其他模型或 Shape 需独立验证。
