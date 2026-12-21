# Index_prolog 与稠密 MQA TopK 融合

`deep_gemm.index_prolog_mqa_logits_topk` 通过一次混合核启动完成 Q/W 投影、K 更新、稠密 MQA 算分及 TopK。适用于 Ascend 950，32 头，每头 128 维，MXFP4。输出索引以每行的起点为零，按位置升序，空位填 INT_MAX。

```python
import deep_gemm as dg

# prolog_inputs 包含 index_prolog 的 15 个输入及 softmax_scale、eps、is_neox。
token_ids, cache = dg.index_prolog_mqa_logits_topk(
    **prolog_inputs,
    cu_seq_len_k_start=starts, cu_seq_len_k_end=ends,
    max_seqlen_k=max_width, topk=512,
)
```

- 直接读取更新后的 K 时，传入单个连续缓存页 `uint8[1,N,1,68]`。物理布局为全页 64N 字节数据后接 4N 字节比例因子。即使整行都入选也会写回 K。
- 若历史已单独收集，增加 `kv=(data,sf)`。这时从该历史算分，并按原规则更新独立的 `index_k_cache`，可以写入多页。若需要按页表读取更新后的多页，请使用[分页版本](../index_prolog_paged_mqa_logits_topk/README.md)。
- `starts` 和 `ends` 为设备上的连续 int32[T]，调用方保证 0≤start≤end≤N、end-start≤max_width，并初始化有效历史。可选的 `candidate_blocks` 与 `candidate_block_size` 遵循稠密 TopK 原接口。

详见[输入、计算与同分规则](index_prolog_mqa_logits_topk_definition.md)和[设备核设计](index_prolog_mqa_logits_topk_design.md)。

## 验证

在 200 机器的物理 5 卡（Ascend950DT_9582）上独立构建，使用新的 JIT 缓存。主机沿用该机器现有的 GCC 12 格式化兼容层和 Deep-JIT 依赖，环境适配未并入项目。下列命令要求有可用的 CANN、torch_npu、DeepGEMM 构建依赖及 msprof。

```bash
export ASCEND_RT_VISIBLE_DEVICES=5
python setup.py build_ext --inplace --force
python -m pytest -q tests/test_index_prolog_mqa_logits_topk.py tests/test_bench_index_prolog_mqa_logits_topk.py
python tests/bench_index_prolog_mqa_logits_topk.py --out /tmp/dense-prolog-profile
```

23 个算子测试和 1 个计时脚本测试通过。两套独立缓存从相同内容开始，逐位对比串联和融合后的索引、候选块、完整 K 缓存及保护区。另有 CPU 参考排名、同分、空行、非零起点、长行宽索引、预填充和无效参数检查。反转 latent 后，直接读取新 K 的算例排名改变，独立 KV 算例排名保持一致，两者均正确更新 K。原稠密接口、候选块、调度和分页融合共 14 项回归通过。

## 性能

下表为直接读取更新后单页的结果。T 为查询数，S 为 K 更新数，N 为每行可见的 KV 长度，TopK 固定为 512。每组预热 6 轮，同一设备流交替执行 30 对串联与融合调用，单位为微秒。最终采集前后检查 5 卡时均未发现其他进程。

两核口径取每轮 `index_prolog` 与 `fp8_fp4_mqa_logits_topk` 两个设备任务耗时之和的中位数。完整串联还包含 W 转 BF16 和 Q、K 比例因子各一次转置。加速比为相应的中位数除以融合耗时中位数。两种口径均不含主机耗时与任务间隙。msprof 确认所测对齐输入每次融合调用只有一个 MIX_AIC 任务。

| T / S / N | 两核 | 完整串联 | 融合 | 两核加速比 | 完整串联加速比 |
|---|---:|---:|---:|---:|---:|
| 96 / 96 / 4096 | 23.9950 | 29.9675 | 21.5245 | 1.1148 | 1.3923 |
| 128 / 128 / 1024 | 19.4800 | 25.3870 | 18.2495 | 1.0674 | 1.3911 |
| 128 / 128 / 4096 | 25.0535 | 30.9335 | 23.3460 | 1.0731 | 1.3250 |
| 128 / 128 / 8192 | 32.3125 | 38.4090 | 29.8220 | 1.0835 | 1.2879 |
| 128 / 128 / 16384 | 113.1445 | 120.2995 | 40.7420 | 2.7771 | 2.9527 |
| 4096 / 2048 / 4096 | 291.5145 | 302.6730 | 291.6325 | 0.9996 | 1.0379 |
| 4096 / 4096 / 4096 | 293.4555 | 303.7420 | 291.7860 | 1.0057 | 1.0410 |
| 128 / 128 / 512 | 19.1170 | 24.6190 | 12.2505 | 1.5605 | 2.0096 |

前七组需要实际算分。按两核口径，只有 128 / 128 / 16384 达到 1.2 倍。该组把每核查询数从 16 降到 4，使 32 个核都分到工作，收益包含调度改进。按完整串联口径，前五组达到 1.2 倍。两组 4096 查询的预填充与两核之和基本持平。最后一组所有位置均入选，省去 Q/W 和算分，单独列出。

[分项数据](../../benchmarks/index_prolog_mqa_logits_topk_950dt.csv)和[逐轮任务记录](../../benchmarks/index_prolog_mqa_logits_topk_950dt_msprof.zip)包含 240 对测量。解压后给基准脚本指定 `--summarize-only --out 解压目录` 即可重新汇总。
