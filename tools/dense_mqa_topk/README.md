# Dense MQA + TopK 的 E8M0 接口、NPU Golden 与实测

[融合代码 1efe32b](https://github.com/hualunjun/DeepGEMM-Ascend/commit/1efe32b50721c63987abc667bf17e9babe067a04) · [模型适配 1fc1c7f](https://github.com/hualunjun/Ascend-Cloud-CI/commit/1fc1c7fd18595dafa7c1442618d78c74dafd8d58) · [完整性能表](kernel.csv) · [逐形状精度](scores.csv)

## 1. Scale 发生了什么变化

旧版 `fa55dd4` 的 Q/K Scale 都是 `torch.int16`。每个 16 位单元承载两个 E8M0 指数。对 128 个逻辑通道，每 32 个通道一个指数，每行每头共 4 字节。最新版本在 Python/C++ 接口、Dense 普通核与 Dense 双输出核的 GM 参数上明确使用 FP8 E8M0。接入代码用 `view` 重新解释存储，数值和字节顺序保持原样。搬运仍然按两字节为一组，MX 指令读取 E8M0。无需对指数进行浮点或整数数值转换。

| 参数，H=32、D=128 | 原来 | 最新接口 |
|---|---|---|
| Q Scale | INT16 [M,32,2] | torch.float8_e8m0fnu [M,32,4]，可展平为 [M×32,4] |
| K Scale | INT16 [N,2] | torch.float8_e8m0fnu [N,4] |
| 已有转置布局的 Scale | INT16 [rows,2]，步幅 [1,rows] | E8M0 [rows,2,2]，步幅 [2,2×rows,1] |
| Q 与 K | MXFP4 E2M1 用 INT8 打包，或 MXFP8 E4M3FN | 保持原输入格式 |
| 输出 | 相对 INT32 Token，另可输出块 ID | 保持原格式。Token 补 INT_MAX，块补 −1 |

设备端见 [mqa_logits_topk.hpp](../../deep_gemm/include/deep_gemm/mqa_logits_topk.hpp)，入口检查与布局处理见 [Host](../../csrc/apis/mqa_logits_topk.hpp)。扩展声明 `mqa_topk_supports_dense_e8m0_scales`。兼容旧的打包 INT16。E8M0 要求最后一维连续，行步幅和偏移按两字节对齐。未融合 logits、Paged 和 Sparse 接口保持原样。

```python
# 接收既有的 INT16 打包 Scale，保留原张量供其他算子使用。
q_scale = packed_q_scale.view(torch.float8_e8m0fnu)
k_scale = packed_k_scale.view(torch.float8_e8m0fnu)
# 若源张量是已转置的二维 [rows,D/64]，则改用下面的成对视图。
paired_scale = packed_mn_scale.unsqueeze(-1).view(torch.float8_e8m0fnu)
```

## 2. 在一个文件里构造未融合 NPU Golden 并对比融合算子

[npu_golden.py](npu_golden.py) 包含输入量化、未融合参考计算、两种融合调用和精度比较。运行时只需要这一个脚本以及已安装的 PyTorch、torch_npu、DeepGEMM 和 Ascend 版 DeepSelect，无需导入仓库的测试脚本。

在仓库根目录执行以下命令。第一条 Python 命令用 FP4 和 FP8 各测一次 S1=135、S2=19968，结果写入 `accuracy.csv`。后两条分别对两种 Scale 布局跑完整矩阵，每种布局覆盖 45 个形状、两种输入类型和两种融合输出模式。

```bash
source /usr/local/Ascend/cann/set_env.sh
python3 tools/dense_mqa_topk/npu_golden.py --device 0
python3 tools/dense_mqa_topk/npu_golden.py --device 0 --grid --layout row --output row.csv
python3 tools/dense_mqa_topk/npu_golden.py --device 0 --grid --layout mn --output mn.csv
```

**参考路径**由 `npu_golden()` 实现。它接收与 Dense 相同的 `(数据, Scale)`、BF16 头权重、INT32 行起止偏移和有效长度上界，在 NPU 上独立计算分数、Token 和候选块，全程不调用融合接口。

1. 以位视图还原未融合 logits 所需的 INT16 Scale。调用 `fp8_fp4_mqa_logits` 得到 BF16 矩阵，每行有效区为前 `ke-ks` 列。原始 KV 的访问区间为 `[ks,ke)`。
2. 在分数矩阵上独立调用 `deep_select.topk` 选 Token，按索引升序写出。参考路径沿用 DeepSelect 自带的同分选择规则，不计算列优先级。
3. 候选块另从**全部有效分数**计算。用 `masked_fill` 排除未定义尾部，末块补齐后 `reshape → amax`。在临时排序矩阵上强制保留末个非空块，再调用 DeepSelect 选块。保留原始块分数用于精度比较。宽度不足或步幅未按 32 字节对齐时，补齐后继续用每行的有效范围屏蔽额外位置。

**对比路径**由 `compare()` 实现。同一组输入先生成一次 Golden，再分别调用普通版和带候选块版 `fp8_fp4_mqa_logits_topk`。两组 Top512 各自对照 Golden 的 Token，带候选块版额外对照 Top2048 块。按各自的索引从未融合分数矩阵取值，在 CPU 上逐行排序比较，要求 BF16 分数及其重复次数完全一致，允许同分索引不同。同时检查有效长度、补位、越界、升序、唯一性和末块保留。

每个 `PASS` 表示该输入的三份结果均通过。CSV 的 `different_tokens` 和 `different_blocks` 分别统计普通版 Token 和双输出版候选块中融合选中、Golden 未选中的有效 ID 数。若两个融合版本的 Token 索引不同，终端还会打印双输出版本的 Token 集合统计。不要使用 `python -O`，它会关闭断言。

如果要用模型已有的输入，在 `npu_golden.py` 所在目录导入以下函数。

```python
from npu_golden import compare, npu_golden

args = (q, kv, weights, ks, ke, max_seqlen_k)
# 单独获取未融合 Golden 时，按需要选择以下任一形式。
single = npu_golden(*args, topk=512)
dual = npu_golden(*args, topk=512, candidate_topk=2048, block_size=8)
token_ids, block_ids = dual.tokens, dual.blocks
# 一次完成 Golden 和两种融合模式的精度对比时，只需要调用这一行。
stats = compare(args)
```

## 3. 241 单算子实测

以下数据来自 [8562348](https://github.com/hualunjun/DeepGEMM-Ascend/commit/8562348) 归档的测试，采集于脚本合并之前。单文件版保留原有未融合 Golden 计算，改为分别校验两路融合输出的 Token 分数。

Ascend 950DT，CANN 9.2.1，PyTorch 2.10。用两个隔离的相关 API 扩展在同一进程加载 `fa55dd4` 和 `1efe32b`，未构建整仓 wheel。固定 H=32、D=128、Token Top512、块长 8、块 Top2048。S1 取 512、1K、2K、4K、8K，S2 取 512、1K、2K、4K、8K、16K、32K、64K、128K。按约定的 RightDownCausal 口径，零基第 i 行可见 `max(0,S2-S1+i)`，末行单独设为 S2。小于 TopK 时只比较有效位置。

### 精度

每种布局共 90 组 FP4/FP8 输入，分别验证普通版和双输出，共 180 个输出模式用例。两种布局均通过，统计表相同。每种布局累计检查 285,696 行。普通与双输出的 Token 完全相同。连续布局另与旧版原始扩展复算，普通、双输出 Token 和块索引逐项相同。下表的索引差异来自与**未融合 Golden** 的比较，所有入选分数均逐行一致。

| Q/K | 输出 | 总行数 | 有效 ID | 集合重合率 | 平均每行不同 | 最大每行不同 |
|---|---|---:|---:|---:|---:|---:|
| FP4 | Top512 | 142,848 | 52,293,893 | 99.6488% | 1.286 | 20 |
| FP4 | Top2048 块 | 142,848 | 140,203,392 | 99.9113% | 0.871 | 47 |
| FP8 | Top512 | 142,848 | 52,293,893 | 99.6482% | 1.288 | 19 |
| FP8 | Top2048 块 | 142,848 | 140,203,392 | 99.9120% | 0.863 | 52 |

另测 FP4、FP8 非零 ks、空行、长度 511/512/513、非整块尾部和全同分。回归覆盖 `test_dense_mqa_e8m0.py`、`test_mqa_candidates.py` 和 `test_dense_qli_bounds.py`，共 37 项通过。

### 纯 Kernel 性能

使用 msprof task-based，在同卡交替执行两个版本。按设备、流和任务 ID 交叉校验 `op_summary`、`task_time` 里的设备时长。排除标记任务、编译、预热、量化、Scale 布局准备和 Python 调用。输入是预先准备的 MN-major 布局。每个 shape 按单核 Duration 的中位数汇总，跨 45 个 shape 取等权几何均值。正百分比表示变慢。

| Q/K | 输出 | INT16 μs | E8M0 μs | 48 次全量复测变化 | 12 次首测变化 | 复测最大相对增幅所在形状 |
|---|---|---:|---:|---:|---:|---|
| FP4 | Top512 | 184.902 | 184.186 | -0.387% | -0.051% | 512 × 32768，+0.12%（+0.233 μs） |
| FP4 | Top512+Blocks | 166.075 | 166.565 | +0.295% | +0.266% | 1024 × 1024，+2.55%（+0.309 μs） |
| FP8 | Top512 | 192.766 | 192.826 | +0.031% | +0.041% | 512 × 512，+1.53%（+0.154 μs） |
| FP8 | Top512+Blocks | 200.942 | 201.187 | +0.122% | +0.178% | 512 × 512，+2.05%（+0.139 μs） |

`kernel.csv` 中 `grid` 是 12 次首测，`full` 是全矩阵 48 次反序复测。`verify` 和 `reverse` 是首测任一路变化绝对值达到 1% 的 15 个输入组合，分别追加 48 次和 96 次测量。短耗时的百分比对发射次序和卡号较敏感，完整保留各次原值。改动的收益是接口明确，单算子没有普遍的提速趋势。
