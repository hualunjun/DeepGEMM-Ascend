# Index_prolog 与分页 MQA TopK 融合

`deep_gemm.index_prolog_paged_mqa_logits_topk` 在同一混合核中计算 Q/W、更新物理页中的 K，然后按逻辑页表选择 TopK。归一化和量化参数沿用 [Index_prolog](../index_prolog/README.md)。目前支持 Ascend 950 上的 32 头、128 维 MXFP4 和每页 64 或 128 个 token。

```python
# prolog_inputs 是调用 dg.index_prolog 的输入字典，含 index_k_cache 和 slots。
# request_ids 对应原分页接口中的 indices。
token_ids, cache = dg.index_prolog_paged_mqa_logits_topk(
    **prolog_inputs,
    context_lens=context_lens, block_table=block_table,
    max_context_len=max_context_len, indices=request_ids, topk=512,
)
```

`cache` 与输入共用存储，`token_ids` 是每行升序逻辑位置，未填满处为 INT_MAX。连续的相同请求号需要一致的页映射，并能覆盖整组最大有效长度。调用方负责保证实际读取的页号有效。K 使用逻辑 DATA | SF 布局。可省略 `schedule_meta`。需要同时输出候选块时可传 `candidate_blocks` 和 `candidate_block_size`。详见[接口约束及计算规则](index_prolog_paged_mqa_logits_topk_definition.md)和[调度与同步](index_prolog_paged_mqa_logits_topk_design.md)。

## 验证与复现

在 200 机器的 5 卡（Ascend950DT_9582）上，将逻辑设备映射为 0。需要可用的 torch_npu、CANN、DeepGEMM 和 msprof 环境。远端独立构建复用了本机已有的 GCC 12 格式化兼容层和 Deep-JIT 依赖，这些环境适配未并入项目。

```bash
export ASCEND_RT_VISIBLE_DEVICES=5
python setup.py build_ext --inplace --force
python -m pytest -q tests/test_index_prolog_paged_mqa_logits_topk.py tests/test_bench_index_prolog_paged_mqa_logits_topk.py
python tests/bench_index_prolog_paged_mqa_logits_topk.py --out /tmp/paged-prolog-profile
```

两份独立缓存从相同字节开始，逐位比较融合和串联的 token 索引、候选块、完整缓存及保护区。覆盖无更新、重复或无效槽、带间隙的物理页、非连续页表、零长度、同分、超 65536 的逻辑位置、通用 K 投影和预填充。CPU 用例按逻辑页还原历史，另用清零历史与反转潜变量检验新写入的 K 对 TopK 的影响。

## 设备耗时

每行按 T / S / 上下文长度 / 页大小 / 每请求查询数 / K 列出。单位为微秒。每组预热 6 轮，再在同一流上交替运行 30 对。取每轮各任务时长之和的中位数。两核仅计 Index_prolog 和分页 MQA TopK，完整串联还计入 W 转 BF16 及 Q 比例因子转置。两种口径均不含预生成元数据、主机时间及任务间隙。输入连续且满足对齐要求，msprof 确认每次融合调用仅有一个 MIX_AIC 任务。测前连续三次采样 AIC、AIV 和 HBM 带宽占用为零，测前后均有其他常驻进程，未独占卡。

| T / S / L / B / G / K | 两核 | 完整串联 | 融合 | 两核加速比 | 完整串联加速比 |
|---|---:|---:|---:|---:|---:|
| 96 / 96 / 4096 / 64 / 6 / 512 | 23.396 | 27.073 | 20.500 | 1.141 | 1.321 |
| 128 / 128 / 1024 / 128 / 4 / 512 | 18.789 | 22.516 | 15.682 | 1.198 | 1.436 |
| 128 / 128 / 4096 / 128 / 4 / 512 | 23.508 | 27.339 | 20.314 | 1.157 | 1.346 |
| 128 / 128 / 8192 / 128 / 4 / 512 | 29.904 | 33.700 | 26.709 | 1.120 | 1.262 |
| 128 / 128 / 16384 / 128 / 4 / 512 | 40.648 | 44.429 | 37.785 | 1.076 | 1.176 |
| 4096 / 2048 / 1031 / 128 / 128 / 512 | 146.444 | 152.567 | 141.345 | 1.036 | 1.079 |
| 128 / 128 / 512 / 128 / 4 / 512 | 14.921 | 18.517 | 5.992 | 2.490 | 3.090 |

前六组均需实际算分。相对两核之和，最高 1.198 倍，按未舍入数值均低于 1.2 倍。相比完整串联，前四组达到 1.2 倍。最后一组上下文长度等于 K，所有有效位置必选，省去 Q/W 和算分，只执行 K 更新和索引输出。该组单独看待。

[分项数据](../../benchmarks/index_prolog_paged_mqa_logits_topk_950dt.csv)与[逐轮 msprof 任务记录](../../benchmarks/index_prolog_paged_mqa_logits_topk_950dt_msprof.zip)保留了不同口径及每组的任务顺序。解压后使用相同脚本加 `--summarize-only --out 解压目录` 可重新汇总。
