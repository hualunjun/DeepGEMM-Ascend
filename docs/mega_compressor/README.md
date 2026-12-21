# mega_compressor

[2026-12-16 · 16×6 Decode 再优化](decode_b16_next.md)　相对 `7c9bf76`，FP4 和 FP8 分别加速 1.221× 和 1.247×，同卡几何平均 1.234×。

[2026-12-16 · Decode batch 16 优化与实测](decode_b16.md)　16×6 的 FP4 / FP8 耗时降低 18.38% / 18.65%，16×1 降低 43.31% / 25.80%。

**2026-12-14 更新**　4 号卡 96×1 的 FP4 / FP8 融合耗时分别为 **18.374 / 18.043 µs**。16×6 为 **19.946 / 18.786 µs**，Prefill 4096 为 **120.7525 / 118.741 µs**。

[最新 msprof 对照表](../DeepInfer融合算子性能汇总.md#megacompressor) · [两批结果 CSV](../../benchmarks/mega_compressor_950dt_20261214.csv) · [原始记录与小算子耗时](../../benchmarks/deepinfer_cv_950dt_20261214.zip)

[12 月 11 日 5 号卡图重放和 DSL 对照](card5.md) · [5 号卡分项计时](card5_breakdown.md)

`deep_gemm.mega_compressor` 在 Ascend 950 上完成 BF16 KV/gate 投影、按特征的 softmax pooling、RMSNorm、尾部 RoPE、动态量化和分页 cmpKV 写入。返回的 BF16 张量是 **RoPE 前的 RMSNorm**，可以直接作为 DeepInfer index-K 投影的输入。

```python
pre_rope_kv = deep_gemm.mega_compressor(
    x, wkv, wgate, state_cache, gamma, start_pos,
    metadata.positions_c[key], metadata.slot_mapping_store_ca[key],
    rotary_emb.cos_sin_cache, kv_cache.ca_cache,
    state_block_table=state_blocks,
    cu_seqlens=cu_q,                       # TH 输入传入，BSH 输入用 None
    seqused=used,                          # None 表示使用全部输入行
    cu_compressed_seqlens=cu_cq if metadata.is_prompt else None,
    cmp_ratio=int(key), norm_eps=eps, is_neox_style=rotary_emb.is_neox_style,
)
```

### 输入与行映射

| 张量 | 约定 |
| --- | --- |
| `x`, `wkv`, `wgate`, `norm_weight` | BF16 连续 ND。`x` 为 `[T,H]` 或 `[B,S,H]`，权重为 `[512,H]`，gamma 为 `[512]`。H 为 128 的倍数。C1 无状态时可将 `wgate`、`state_cache` 和 `state_block_table` 设为 None。 |
| `state_cache` | FP32 环形缓存。DeepInfer 布局为 `[blocks,ring,2,512]`，两段依次是 gate 和 KV。DSL 布局为 `[blocks,ring,1024]`，两段依次是 KV 和 gate。支持块间 stride。 |
| `state_block_table`, `start_pos`, `seqused` | INT32。`start_pos[B]` 是当前输入首 token 在序列中的绝对位置。`seqused[B]` 是请求本次的有效 token 数。ring 的 block 可以按请求传 `[B]`，decode 也支持按输入 token 传 `[T]`，同一请求的有效 token 使用同一 block。 |
| `cu_seqlens`, `cu_compressed_seqlens` | INT32 前缀和，形状为 `[B+1]`。TH 使用前者划分输入请求。Prefill 使用后者划分输出请求。 |
| `positions_c`, `slot_mapping_store_ca` | 一维、等长的 RoPE 位置和物理 slot。位置支持 INT32 / INT64，slot 为 INT32。`-1` 跳过 cmpKV 写入，有效压缩行仍返回 RMSNorm。 |
| `cos_sin_cache`, `cmp_kv_cache` | 三角函数表为 FP32 `[P,R]`，前半是 cos、后半是 sin，R 取 64 或 128。主缓存为 UINT8 `[pages,page_size,1,288或528]`，支持页间 stride。 |

压缩率为 1 或 2。每个请求本次产生 `(start_pos % cmp_ratio + seqused) // cmp_ratio` 个完整组。C2 在奇数起点从 ring 取出上一 token，与当前首 token 合并。ring 写回保留各 slot 最新的 FP32 投影值。

返回张量形状为 `[len(positions_c),512]`。Decode 按原输入行对齐，在组末 token 行输出，未成组行和 padding 行置零。Prefill 按压缩行输出，DeepInfer 为空请求预留的占位行置零。请求元数据须满足长度和前缀和约定，起点非负，有效位置在三角函数表内。并行请求使用不同的 ring block，同一次调用内有效写入 slot 唯一。

### 精度与物理记录

投影按 FP32 累加。C2 对每个特征沿两个 token 做稳定 softmax 加权，pooling 结果舍入 BF16，再以 FP32 计算 RMSNorm。RoPE 从返回的 BF16 归一化值开始，只旋转最后 R 个特征，支持相邻元素配对或 NeoX 半区配对。旋转后的值舍入 BF16 再分组量化。

| 每 token 字节数 | 数据 | 随行 scale |
| --- | --- | --- |
| 288 | 512 个 E2M1 值打包为 256 B，偶数下标在低半字节 | 每 16 个特征一个 E4M3 scale，共 32 B |
| 528 | 512 个 E4M3 值 | 每 32 个特征一个 UE8M0 scale，共 16 B |

每个物理地址由 `(slot // page_size) * page_stride_bytes + (slot % page_size) * record_bytes` 决定。

### 内核与验证

一次 MIX launch 使用一个 Cube 配两个 Vector。H=5120 的 96-token decode 使用 48×64 投影分块。同一请求有一个压缩行时，八个 warp 协作计算该行；有多个短行时，不同 warp 组可并行处理。长 prefill 将同一请求的行分配到多个 Vector，保留 ring 中原始的 FP32 KV 和 gate 投影。

B=1、T=4096、H=5120、C2 且有 32 个 Cube 时，内核在设备上检查有效长度、偶数起点和输出范围。完整请求分两波执行。每个 Cube 生成同一组 128 通道的 KV 和 gate，并把 256 个 token 的结果沿 token 维拆给配对的两个 Vector。Vector 在片上做 pooling，再通过工作区汇合四个通道分片，计算完整的 512 维 RMSNorm、RoPE 和量化输出。奇数起点和含填充的长请求使用支持历史 ring 的分波实现。调用为动态元数据预留的 GM 工作区是 `4096 * T` 字节。

从仓库根目录运行正确性测试。用例包括独立 CPU 参考、跨调用 ring、空 prefill、4096 行完整请求、4129 行奇数起点、页间保护区及 cmpKV 的逐字节对照。

```bash
python -m pytest -q tests/test_mega_compressor.py
```

### 性能对照

默认基线采用 DeepInfer 单卡 C2 主缓存路径。按 Gate、A 的顺序合并投影权重，通过 `bf16_gemm_nt` 生成 FP32 score 和 latent。接着调用 `compress_and_update_state_decode` 或 `compress_and_update_state_prefill`。最后调用 `fused_norm_rope_cast_store_kvcache`，保留 RoPE 前的 BF16 RMSNorm 并写入量化缓存。运行时需能导入 DeepInfer 及其 Ascend TileLang 依赖。指定 `--baseline decomposed` 可复测早先的 ACLNN / torch_npu 拆分参考链。

每个形状先检查 RMSNorm 结果和全部缓存，再交替测量两条路径。独立参考以 FP64 计算 pooling 和 RMSNorm，并在两步各执行一次 BF16 舍入。两条路径的 pooling 乘加顺序在 BF16 中点附近可能产生不同的末位；超出常规两两容差的融合结果必须与独立金标逐位相同。缓存编码以各自实际返回的 RMSNorm 为起点，并对整个物理缓存逐字节比较。

```bash
python benchmarks/time_mega_compressor.py --mode eager --pairs 31 --csv eager.csv --min-speedup 2
python benchmarks/time_mega_compressor.py --calls 4  --replays 4 --csv graph4.csv  --min-speedup 2
python benchmarks/time_mega_compressor.py --calls 32 --replays 8 --stages-csv deepinfer_stages.csv --csv graph32.csv --min-speedup 2
```

eager 测量普通 Python API 从调用到 NPU 完成的一次延迟。Graph 使用 NPU event 计时并除以调用数；短图和长图分别衡量不同摊销程度的重放开销。比例取“小算子耗时中位数 ÷ 融合耗时中位数”。如有用例低于指定门限，脚本在写完所有用例的 CSV 后返回非零。

#### Ascend950DT 历史实测（拆分参考链）

2026-12-10 在 `a5_16_200` 的 Ascend950DT_9582 上测量，使用 CANN 9.3、PyTorch 2.10.0 和 torch_npu 2.10.0.post8。测试参数为 H=5120、D=512、压缩比 2、交错 RoPE 64。输入与权重是固定种子生成的 BF16 二进制分数，便于独立校验 FP32 投影。两组 decode 均有 96 个输入 token，起点交替为 8192 和 8193，各产生 48 个有效压缩行。单请求 prefill 从位置 0 开始，4096 个 token 产生 2048 行。

下表延迟为融合算子 / 拆分参考链中位数，单位为 µs。eager 采集 31 对，两个 Graph 模式各采集 11 对。

| 输入 | cmpKV | eager 延迟 | 加速 | 短图（4 次调用）延迟 | 加速 | 长图（32 次调用）延迟 | 加速 |
|---|---|---:|---:|---:|---:|---:|---:|
| Decode 96×1 | FP4 | 74.03 / 797.17 | 10.77× | 39.60 / 91.65 | 2.31× | 28.04 / 89.63 | 3.20× |
| Decode 96×1 | FP8 | 69.37 / 613.35 | 8.84× | 39.36 / 71.33 | 1.81× | 23.02 / 69.65 | 3.03× |
| Decode 16×6 | FP4 | 79.89 / 830.16 | 10.39× | 39.12 / 91.61 | 2.34× | 32.81 / 89.87 | 2.74× |
| Decode 16×6 | FP8 | 70.32 / 583.60 | 8.30× | 39.17 / 71.59 | 1.83× | 25.88 / 69.75 | 2.70× |
| Prefill 1×4096 | FP4 | 165.66 / 632.17 | 3.82× | 124.65 / 264.15 | 2.12× | 122.68 / 261.33 | 2.13× |
| Prefill 1×4096 | FP8 | 167.40 / 477.18 | 2.85× | 124.22 / 199.67 | 1.61× | 122.74 / 206.59 | 1.68× |

相对拆分参考链，普通调用 6/6 达到 2×，短图 3/6，长图 5/6。长图唯一低于门限的是 4K FP8，融合耗时 122.74 µs，小算子耗时 206.59 µs，2× 要求融合耗时不超过 103.30 µs。同板单独执行相同形状的 ACLNN 投影测得 104.57 µs。针对本算子的正确性回归在该板上共 20 项通过。

原始配对样本见 [eager](../../benchmarks/mega_compressor_950dt_eager.csv)、[短图](../../benchmarks/mega_compressor_950dt_graph4.csv)和[长图](../../benchmarks/mega_compressor_950dt_graph32.csv)。

初版融合、DSL、优化融合及拆分链逐 kernel 的同板计时见[算子耗时明细](timings.md)。DeepInfer 的整模 profiling 已按 Decode 和 Prefill 提取了共享投影、两段压缩以及主 KV 尾段的耗时，见[现场调用与设备明细](timings.md#deepinfer-整模-profiling)。12 月 14 日已单测 ACLNN/Torch 拆分链。DeepInfer 原生三段调用的独立基准仍未运行。

96-token Decode 的全核指令重叠、4K 分片验证和对照版本见 [Cube 与 Vector 时间线](cv_overlap.md)。
