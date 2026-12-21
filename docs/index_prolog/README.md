# Index_prolog

`deep_gemm.Index_prolog` 和 `deep_gemm.index_prolog` 指向同一个函数。输入依次为
`indexer_prologue_qw` 和 `index_prolog_k` 的张量，返回
`(q, descale_q, w, index_k_cache)`。最后一项原地更新。Q/W 行数 T 和压缩 K 行数 S 可独立设置。
详见[接口与数值定义](index_prolog_definition.md)、[分核与存储设计](index_prolog_design.md)和[验证状态](STATE.md)。

[200 机器实测报告](verification_950dt.md)列出了融合优化版在 5 号卡的精度、三批性能数据和 4 号卡的初版结果。

## 一键验证

在配置好 CANN、Bisheng、PyTorch、torch_npu 和项目依赖的 Ascend 950 机器上，从仓库根目录执行。参数为当前进程可见的逻辑设备号。

```bash
bash scripts/validate_index_prolog.sh 0
```

脚本创建独立的临时目录，打印目录位置，运行分核和计时解析测试，重建扩展，然后运行融合算子及两个原算子的精度测试。原 K 算子中依赖 DeepInfer 的用例需要匹配版本的 DeepInfer 在 PYTHONPATH 中。融合测试本身不依赖 DeepInfer。

精度检查逐字节比较 Q、Q 尺度和整段 K 缓存，包括未写入的槽、页间填充和前后保护区。W 与原算子逐元素精确比较。另用 CPU 计算可精确表示的 Q/W 参考值，用正负常量构造可独立推导的 K 编码。用例包括空 K、分核阈值、部分尾块、无效和重复槽位、哈希碰撞、不同 RoPE 模式、非连续输出和可用核心数变化。

## 性能口径

在一条流上用相同数据分别执行原始 QW、原始 K 和融合核。预先完成静态权重转换、准确性检查、JIT 和 6 轮预热。正式采集 30 轮，交替交换基线和融合核的先后顺序。每轮要求 CANN msprof 的 op_summary 中恰有对应的三个任务。多余、遗漏、重复或次序错误的记录会使测试失败。

| 用例 | T | S | 页内槽数 |
| --- | ---: | ---: | ---: |
| Decode | 96 | 96 | 64 |
| Prefill | 4096 | 4096 | 128 |
| Prefill 压缩 K | 4096 | 2048 | 64 |

每轮先将两次独立调用的 `Task Duration(us)` 相加，所有轮次的和取中位数。将该值除以融合核耗时中位数得到加速比。每个用例单独要求 ≥ 1.5×，任意一项未达标会保留报告并返回非零状态。脚本不计入主机发射间隔。默认使用连续、对齐的输入和自动分配的输出。传入非连续视图或指定输出时，接口可能额外发射拷贝任务。

`accuracy.log` 保存精度结果，`perf/summary.json` 保存各组耗时、目标耗时及判定。每组目录另有 `samples.csv`、采集配置和原始记录。已有编译环境时可单独运行基准或复算。

```bash
python3 tests/bench_index_prolog.py --device 0 --out ./index-run --cases 96:96:64 4096:4096:128 4096:2048:64
python3 tests/bench_index_prolog.py --summarize-only --out ./index-run
```
