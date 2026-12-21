# mega_compressor 算子耗时

**2026-12-14 更新**　4 号卡 96×1 的 FP4 / FP8 融合耗时分别为 **18.374 / 18.043 µs**。16×6 为 **19.946 / 18.786 µs**，Prefill 4096 为 **120.7525 / 118.741 µs**。

[最新 msprof 对照表](../DeepInfer融合算子性能汇总.md#megacompressor) · [两批结果 CSV](../../benchmarks/mega_compressor_950dt_20261214.csv) · [原始记录与小算子耗时](../../benchmarks/deepinfer_cv_950dt_20261214.zip)

## 历史记录

[12 月 11 日 5 号卡图重放和 DSL 对照](card5.md) · [5 号卡分项计时](card5_breakdown.md)

2026-12-10 在 `a5_16_200` 的 Ascend950DT_9582（卡 3）上测量。表中耗时单位为 µs/次。输入为 H=5120、D=512、C2 压缩、尾部 64 维交错 RoPE。两组 decode 各 96 个输入 token，产生 48 个有效压缩行。4K prefill 产生 2048 行。

## 同板实测

| 输入（B×S） | cmpKV | 初版融合 | DSL 核心 | DSL＋拆分尾段 | 优化融合 | 拆分参考链 | 初版 / 优化 | DSL 完整链 / 优化 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Decode 96×1 | FP4 | 56.76 | 351.20 | 412.44 | 28.04 | 89.76 | 2.02× | 14.71× |
| Decode 96×1 | FP8 | 45.00 | 351.20 | 390.58 | 22.99 | 69.84 | 1.96× | 16.99× |
| Decode 16×6 | FP4 | 44.51 | 20.24 | 68.44 | 32.95 | 89.66 | 1.35× | 2.08× |
| Decode 16×6 | FP8 | 36.02 | 20.24 | 48.23 | 25.93 | 69.81 | 1.39× | 1.86× |
| Prefill 1×4096 | FP4 | 6389.35 | 120.20 | 222.92 | 122.89 | 262.92 | 51.99× | 1.81× |
| Prefill 1×4096 | FP8 | 4370.85 | 120.20 | 166.71 | 122.47 | 205.69 | 35.69× | 1.36× |

初版和优化版均通过一次 MIX kernel 完成投影、压缩、ring 更新、RMSNorm、RoPE、动态量化和 cmpKV 写入，并返回 RoPE 前的 RMSNorm。初版 / 优化为两条完整融合路径耗时中位数之比。

DSL 核心来自 cannbot-dsl 的 `samples/attention/mega_compressor/mega_compressor.py`，包含投影、压缩、ring 更新和 RMSNorm。它与缓存格式无关，每个形状只测一次。DSL＋拆分尾段是在核心返回后执行 RoPE、动态量化、物理 slot 写入，并在 decode 恢复返回布局，按完整调用计时。96×1 由三次 32×1 串行调用完成，16×6 直接使用 BSH，1×4096 使用 TH。96×1 的耗时已覆盖全部 96 个 token。表中“DSL 完整链 / 优化”取 DSL 加拆分尾段与优化融合的耗时中位数之比。六组中有三组达到 2×，其中 96×1 的两组包含 DSL 拆批执行的开销。

## DeepInfer 整模 profiling

数据取自 `a5_16_200:/home/l00833134/00Agent/DeepInfer/data` 中已有的两份 Excel。Decode 表共有 601 条设备记录，Prefill 表有 1102 条。每份都出现三组 C2 压缩。下表为三次出现的设备耗时中位数，单位为 µs。小计和合计先在每次出现内相加，再取中位数。

| 主 KV 路径 | Decode，96 token | Prefill，4096 token |
|---|---:|---:|
| 共享 BF16 投影，5120 → 1056 | 14.633 | 109.585 |
| 更新 FP32 ring | 7.503 | 4.087 |
| C2 加权压缩 | 3.048 | 18.585 |
| RMSNorm、RoPE、动态量化、写 cmpKV | 4.504 | 9.177 |
| 压缩两次发射小计 | 10.612 | 23.177 |
| 投影后的主 KV 三次发射小计 | 14.798 | 32.354 |
| 含共享投影的四次发射合计 | 29.314 | 141.712 |

**实际发射顺序。** Decode 的 `_compress_and_update_state_decode_kernel` 先写 ring，随后 `_kernel_1` 从 ring 读取压缩窗口并做 pooling。Prefill 的 `_compress_and_update_state_prefill_kernel` 先做 pooling，再由 `_kernel_1` 保存序列尾部状态。两者的下一个 `_fused_norm_rope_cast_store_kvcache_kernel` 均对应主 KV 尾段，保留 RoPE 前的 RMSNorm 并写 cmpKV。归属依据是三组重复的发射顺序，以及 DeepInfer 的 `v4_modules/attn.py`、`v4_modules/compress.py`、`v4_modules/index_attn.py` 和 `tilelang_ops/asc/compress.py` 调用顺序。

**投影与索引分支。** 每组上游都有 `bf16_gemm_impl`，符号携带 N=1056、K=5120。紧接的 Slice 显示 Decode 为 `[96,1056] → [96,32]`，Prefill 为 `[4096,1056] → [4096,32]`。结合 DeepInfer 的权重拼接顺序，1056 列包含 gate 512、latent 512 和 index weights 32。四次发射合计计入整个共享投影。投影后的 32 列 Slice 和 Cast 属于 index weights。主 KV 尾段后紧邻的同名 kernel 对应 index-Q，其耗时中位数分别是 7.230 和 41.999 µs。随后还有 index-K 投影和变换。这些索引分支的耗时均从主 KV 小计中排除。

**逐次核对。** Excel 行号依次列出共享投影、第一段压缩、第二段压缩和主 KV 尾段。四段的设备执行时间排除了中间穿插的 Q/索引工作和等待时间。工作簿未记录自定义尾段的输入形状、主缓存量化格式，也未直接标明 compressor 的 B×S 拆分。因此这两组样本支持 96 / 4096 token 的现场耗时对照，无法据此分别判定受控基准六个用例的 2× 目标。

| 场景 | 出现序号 | Excel 行号 | 投影后小计（µs） | 含共享投影合计（µs） |
|---|---:|---|---:|---:|
| Decode | 1 | 45、52、53、54 | 14.798 | 29.314 |
| Decode | 2 | 119、126、127、128 | 15.147 | 30.272 |
| Decode | 3 | 200、207、208、209 | 13.794 | 28.427 |
| Prefill | 1 | 63、70、71、72 | 32.354 | 141.712 |
| Prefill | 2 | 281、288、289、290 | 32.561 | 142.146 |
| Prefill | 3 | 507、514、515、516 | 30.720 | 140.632 |

Decode 源表为 `kernel_details-DeepInfer-D.xlsx`，SHA-256 为 `6098f48e66315253651434cfa82e4d74e06784100f0b2186bcac46b86a108340`。Prefill 源表为 `kernel_details-P-deepseek.xlsx`，SHA-256 为 `0942d355b836abad72eeab777972713e52befeecc54777e6b7d582d82d762937`。摘录保留原始 kernel 符号、Excel 行号、开始时间、耗时及形状字段，共 54 行，含用于辨识同名算子的索引分支记录。[整模 profiling 摘录](../../benchmarks/mega_compressor_deepinfer_model_profile.csv)

## DeepInfer 独立小算子基准

参考 `DeepInfer/deepinfer/model_executor/models/v4_modules/compress.py` 的单卡 C2 主缓存路径。计时脚本默认按下表的三个调用执行，投影宽度为主 KV 的 1024 列。该基准尚未单独运行。上节的整模记录包含共享的 32 列 index weights。

| 调用 | 作用 | 本轮耗时 |
|---|---|---|
| `deep_gemm.bf16_gemm_nt` | 拼接 Gate 和 A 的权重，一次投影得到 FP32 score 和 latent | 未测 |
| `compress_and_update_state_decode` / `compress_and_update_state_prefill` | 读取历史状态、执行 C2 加权压缩并更新 FP32 ring，返回 BF16 | 未测 |
| `fused_norm_rope_cast_store_kvcache` | 同一次调用保留 RoPE 前 RMSNorm、做 RoPE、动态量化并写 cmpKV | 未测 |
| 完整调用链 | 从输入 hidden states 到 RMSNorm 输出和缓存更新 | 未测 |

独立计时入口为 `benchmarks/time_mega_compressor.py --baseline deepinfer --stages-csv stages.csv --csv chain.csv --calls 32 --replays 8`。阶段表和整链表使用不同的采样，程序以实测整链计算加速比。

## 拆分参考链的小算子耗时

这组数据来自早先的 ACLNN / torch_npu 拆分实现。该链与 DeepInfer 计算相同目标，但投影调用、压缩及融合尾段的算子边界不同。这里只用于定位已有实现的耗时。下表以同一次调用内的相关 kernel 耗时之和计算阶段中位数，横线表示该形状无需执行该阶段。

| 项目 | 96×1 FP4 | 96×1 FP8 | 16×6 FP4 | 16×6 FP8 | 1×4096 FP4 | 1×4096 FP8 |
|---|---:|---:|---:|---:|---:|---:|
| KV/gate 投影 | 10.97 | 10.59 | 11.04 | 10.64 | 105.77 | 105.85 |
| 历史 ring 读取与压缩组索引 | 9.46 | 9.37 | 9.36 | 9.35 | — | — |
| Softmax | 5.52 | 5.54 | 5.58 | 5.48 | 16.79 | 17.17 |
| 加权 pooling 与 BF16 转换 | 9.56 | 9.39 | 9.51 | 9.29 | 21.35 | 21.70 |
| RMSNorm | 5.68 | 5.53 | 5.73 | 5.72 | 6.64 | 6.27 |
| RoPE 查表、旋转及输出拼接 | 13.52 | 13.47 | 13.60 | 13.58 | 28.92 | 29.34 |
| 动态量化及载荷打包 | 31.97 | 9.82 | 31.84 | 9.68 | 73.18 | 17.38 |
| 写 cmpKV | 4.31 | 4.28 | 4.21 | 4.34 | 6.26 | 7.34 |
| 更新 ring | 4.32 | 4.36 | 4.38 | 4.30 | 7.13 | 7.85 |
| 整理 RMSNorm 返回布局 | 4.92 | 4.69 | 4.91 | 4.75 | — | — |

### 各设备 kernel

每项为该设备 kernel 在完整拆分链中的耗时中位数。decode 的 FP4 / FP8 每次调用分别发射 35 / 25 个 kernel，prefill 分别发射 31 / 21 个。相同设备算子在不同位置的调用按功能分别列出。

| 项目 | 96×1 FP4 | 96×1 FP8 | 16×6 FP4 | 16×6 FP8 | 1×4096 FP4 | 1×4096 FP8 |
|---|---:|---:|---:|---:|---:|---:|
| KV/gate 联合投影（`MatMulV3`） | 10.97 | 10.59 | 11.04 | 10.64 | 105.77 | 105.85 |
| 收集上一 token 的 ring 行（`GatherV2`） | 2.93 | 2.98 | 2.31 | 2.33 | — | — |
| 拼接投影与历史行（`ConcatD`） | 3.15 | 3.13 | 3.63 | 3.64 | — | — |
| 按压缩组收集相邻行（`GatherV2`） | 3.26 | 3.26 | 3.37 | 3.35 | — | — |
| 取 softmax 的 gate 输入（`Slice`） | 2.18 | 2.16 | 2.18 | 2.16 | 6.41 | 6.47 |
| 沿两个 token 做 softmax（`SoftmaxV2`） | 3.36 | 3.38 | 3.39 | 3.33 | 10.64 | 10.64 |
| softmax 权重乘 KV（`Mul`） | 3.63 | 3.58 | 3.61 | 3.54 | 7.99 | 8.42 |
| 沿组内 token 求和（`ReduceSum`） | 3.87 | 3.69 | 3.87 | 3.69 | 7.97 | 8.23 |
| pooling 结果转 BF16（`Cast`） | 2.01 | 2.02 | 2.00 | 2.01 | 5.26 | 5.24 |
| 计算并保留 RMSNorm（`RmsNorm`） | 5.68 | 5.53 | 5.73 | 5.72 | 6.64 | 6.27 |
| 按位置读取 cos（`GatherV2`） | 1.79 | 1.79 | 1.82 | 1.81 | 4.22 | 4.47 |
| 按位置读取 sin（`GatherV2`） | 1.60 | 1.58 | 1.64 | 1.64 | 3.50 | 3.72 |
| 取尾部 64 通道（`Slice`） | 1.28 | 1.31 | 1.30 | 1.30 | 3.90 | 3.77 |
| RoPE 输入转 FP32（`Cast`） | 1.39 | 1.38 | 1.39 | 1.39 | 4.24 | 4.08 |
| 交错 RoPE（`RotaryPositionEmbedding`） | 4.26 | 4.26 | 4.24 | 4.27 | 6.25 | 6.22 |
| 旋转结果转 BF16（`Cast`） | 1.42 | 1.43 | 1.41 | 1.41 | 3.22 | 3.36 |
| 拼接未旋转通道和旋转结果（`ConcatD`） | 1.77 | 1.73 | 1.74 | 1.72 | 3.47 | 3.64 |
| FP4 分组输入转 FP32（`Cast`） | 1.69 | — | 1.69 | — | 3.50 | — |
| FP4 绝对值（`Abs`） | 1.84 | — | 1.81 | — | 4.10 | — |
| FP4 每 16 通道取最大值（`ReduceMax`） | 2.67 | — | 2.68 | — | 4.87 | — |
| FP4 最大值乘 1/6（`Mul`） | 1.53 | — | 1.54 | — | 2.92 | — |
| FP4 限制 scale 范围（`ClipByValueV2`） | 1.50 | — | 1.50 | — | 3.00 | — |
| FP4 scale 转 E4M3（`Cast`） | 1.37 | — | 1.39 | — | 4.22 | — |
| FP4 读取舍入后的 scale（`Cast`） | 1.60 | — | 1.61 | — | 2.25 | — |
| FP4 求 scale 倒数（`Reciprocal`） | 1.80 | — | 1.82 | — | 4.78 | — |
| FP4 按 scale 归一化（`Mul`） | 3.82 | — | 3.60 | — | 6.68 | — |
| FP4 限制到 ±6（`ClipByValueV2`） | 2.31 | — | 2.27 | — | 3.72 | — |
| FP4 填充硬件 32 通道组（`PadV3`） | 3.58 | — | 3.62 | — | 7.78 | — |
| FP4 打包 E2M1（`DynamicMxQuant`） | 4.48 | — | 4.61 | — | 13.79 | — |
| FP4 取有效载荷（`Slice`） | 1.49 | — | 1.48 | — | 6.36 | — |
| FP4 拼接载荷与 scale（`ConcatD`） | 2.15 | — | 2.17 | — | 4.66 | — |
| FP8 E4M3 + UE8M0 动态量化（`DynamicMxQuant`） | — | 4.71 | — | 4.69 | — | 6.76 |
| FP8 检查零 scale（`Equal`） | — | 1.55 | — | 1.42 | — | 3.11 |
| FP8 修正零 scale（`MaskedFill`） | — | 1.45 | — | 1.39 | — | 2.72 |
| FP8 拼接载荷与 scale（`ConcatD`） | — | 2.13 | — | 2.16 | — | 4.87 |
| 按物理 slot 写 cmpKV（`ScatterNdUpdate`） | 4.31 | 4.28 | 4.21 | 4.34 | 6.26 | 7.34 |
| 取 ring 保留的最后 8 行（`GatherV2`） | — | — | — | — | 2.34 | 2.78 |
| 写 FP32 ring（`ScatterNdUpdate`） | 4.32 | 4.36 | 4.38 | 4.30 | 4.77 | 5.09 |
| 清零 decode 的返回张量（`ZerosLike`） | 2.22 | 2.03 | 2.20 | 2.03 | — | — |
| 把有效 RMSNorm 放回对应 token 行（`ScatterUpdate`） | 2.70 | 2.66 | 2.71 | 2.72 | — | — |

## 采样与校验

- 运行环境为 CANN 9.3、PyTorch 2.10.0、torch_npu 2.10.0.post8、CANNBotDSL 0.8.4。
- 整链使用 NPU event，每张图捕获 32 次调用，每个样本重放 8 次，取 11 个样本的中位数。JIT、输入构造与 profiler 均在整链计时之外。
- 逐 kernel 数据单独使用 Level 1 profiler，图内捕获 8 次调用并重放 2 次。每组均核对了 16 次调用的设备 kernel 名称、类型和发射顺序。分项与整链使用不同的采样方式，分项相加可能与整链耗时不同。
- 所有已测实现均在计时前检查了 BF16 RMSNorm 和 FP32 ring。完整路径还按各自返回的 RMSNorm 生成参考缓存，逐字节核对全部物理页和未写 slot。
- 设备主头文件 SHA-256 初版为 `04b90feeed654a0d75b241d52054ffd511023ab54053bffe6b500da2a4aec640`，优化版为 `e7a9fd2c75c3241f53c8cb77e558cc7468efb1b90fd32b1c3ec55149f2187999`。上游 DSL 源文件 SHA-256 为 `f5cda1ec11349f12b242e8908ca9ab617add666e46184923f8bf51fca0674eef`。

[汇总 CSV](../../benchmarks/mega_compressor_950dt_breakdown.csv) · [27 组原始样本、设备记录和本次采集脚本](../../benchmarks/mega_compressor_950dt_breakdown_raw.zip)
