# SMQA TopK 优化与实测数据

本目录整理 ylx_smqa_topk 的非分页实现（代码基线 c62ba24）。[详细设计与时序图](../sparse_mqa_logits_topk.md)包含 UB 分配、选路条件和消融试验，[模型接入文档](https://github.com/hualunjun/Ascend-Cloud-CI/blob/ylx_smqatopk/doc/smqa-topk-prefill.md)说明如何将同一份实现用于部署版扩展。下列数据来自已有 950DT 测试。本次整理只做离线校验。

## 计算与优化点

每行仅对候选块覆盖的有效 token 计算 `sum_h weights[h] * ReLU(dot(Q[h], KV[token]))`。选择得分最高的 K 个位置，按位置升序输出。模型调用 `fp8_fp4_sparse_mqa_logits_topk`，不输出 BF16 分数。有效紧凑列 c 对应全局位置 `block_ids[c//B]*B + start%B + c%B`，短行末尾补 INT32_MAX。返回值和全局位置的调试入口为 `sparse_mqa_logits_topk`。

| 代码 | 执行逻辑与节省的工作 |
|---|---|
| [Host API](../../csrc/apis/attention.hpp) 和 [JIT](../../csrc/jit_kernels/sparse_mqa_logits.hpp) | 检查形状、类型和容量。按 K 档位与输出模式实例化，紧凑输出省去分数写回和全局映射 |
| [路径选择](../../deep_gemm/include/deep_gemm/layout/sparse_mqa_topk.hpp) | FP4、32 头、K=512 的仅索引路径可按声明宽度、行组数与核利用率选择整行驻留。宽度上限 8192。每个 AIV 保留两行键，收尾一次选择，无跨核候选交换 |
| [QMQA 调度](../../deep_gemm/include/deep_gemm/sparse_mqa_logits.hpp) 和 [SIMD 规约](../../deep_gemm/include/deep_gemm/simd/sparse_mqa_logits.hpp) | 每组最多 4 行，共享候选块并集。AIC 做 QK，AIV 做逐头激活、加权、规约和有效列压紧。每个 512 列 Split 的分数完成数值规约后释放 score 槽，再在 UB 筛选。下一次 FIX 可并行推进，向量流水仍可能受池重建影响 |
| [向量选择](../../deep_gemm/include/deep_gemm/simd/sparse_mqa_topk.hpp) | K=512 的流式路径每行池容量 2816。将 BF16 映射为有序键，按旧阈值压紧键与列号，容量不足时用高低字节直方图找新阈值，按并列配额稳定保留 K 项。阈值单调不降，避免每个 Split 全排序 |
| [跨核合并](../../deep_gemm/include/deep_gemm/sparse_mqa_topk.hpp) | KV 切分让同一行的不同列分属不同核，每列的头规约在本核完成。完整行直接输出，跨核的首尾行组只写局部 K 个键与列号到工作区。同步后 merge_boundaries 合并候选。被本段淘汰的列已有至少 K 个更优或同分靠前的列，故可安全丢弃 |

## 独立验证

从仓库根目录运行。前四条仅需 Python 标准库和 C++20 编译器。

```bash
python3 tests/smqa_topk_golden.py
python3 docs/smqa_topk/verify.py
c++ -std=c++20 -O2 -Ideep_gemm/include tests/test_sparse_mqa_topk_schedule.cpp -o /tmp/smqa_schedule
/tmp/smqa_schedule

# 以下需要已构建的扩展、CANN、PyTorch 与 torch_npu
PYTHONPATH=. python3 tests/test_sparse_mqa_topk.py
PYTHONPATH=. python3 tests/test_sparse_mqa_topk.py --bench --rows 1024 --k 512
```

[CPU golden](../../tests/smqa_topk_golden.py) 接受 `python3 tests/smqa_topk_golden.py row.json`。例如下列单行用例输出紧凑列 [1,2]、全局位置 [2,3] 和分数 [3,2]。短行分数填充在 JSON 中写为 null。

```json
{"q":[[1]],"kv":[[0],[-1],[3],[2]],"weights":[1],"blocks":[0,-1],"start":1,"end":4,"block_size":8,"k":2}
```

CPU 版输入为已反量化的逻辑向量，可用小维度检验映射，不模拟 MXFP4 舍入。检验设备输出时可调用 `verify(scores, k, actual, reference)`，传入普通 SMQA 有效 BF16 分数、融合紧凑列和小算子链紧凑列的 Python 列表。允许边界同分替换，同时检查分数集合、唯一性、升序、填充和严格大于 95% 的交集。K=512 且满行时至少重合 487 项。[NPU 测试](../../tests/test_sparse_mqa_topk.py)另行验证设备数值和两种输出。其 bench 是独立微基准，与下表测量协议不同。

## 单算子结果

[operator.csv](operator.csv) 每行一个形状。MXFP4，32 头，D=128，K=512，B=8，声明容量 2048 块。有效宽度为 min(KV, 16384)，16K 之后块数固定，物理地址更分散。声明宽度 16384，因此本表验证流式路径。短行驻留收益另见详细设计。请求内共享候选，各请求 KV 独立。Q 为 batch × seq，kv_k 以 1024 token 为单位。Q=48 和 96 覆盖 4K 至 128K，其他三档覆盖 16K 和 32K。

小算子链为普通 SMQA 加 DeepSelect，仅输出索引。预热 5 次，每图 30 次调用，预回放一次后用 NPU Event 计 9 次回放，取单次调用中位数。各形状按种子 47、2026 取几何平均，表中各形状等权再取几何平均。排除输入准备、元数据、编译、捕图和回传。local_chain_min 和 local_chain_sum 为两种子逐行交集的最小值和总和。bad、unstable、below 和 fail 分别记录异常索引、回放不稳定、分数边界异常和重合率不达标。

| Q | 形状数 | 小算子链 µs | 融合 µs | 时延降幅 | 最少重合 / 512 |
|---:|---:|---:|---:|---:|---:|
|48|18|23.220|21.000|9.56%|503|
|96|54|48.020|41.087|14.44%|500|
|128|8|64.004|54.204|15.31%|501|
|256|8|126.082|107.548|14.70%|503|
|512|8|237.162|206.425|12.96%|500|
|全部|96|53.136|45.954|13.52%|500|

96 个形状均通过且融合更快，逐行平均重合率 99.6558%。另有[早期单算子数据](../sparse_mqa_logits_topk_950dt.json)，输入与计时口径不同，未混入本表。

## Prefill 98K 模型验证

DeepSeek-V4.1-Flash，8 卡，DP8、EP8、TP1、CP1，Eager。每请求输入 100352 个 token，其中缓存 97536 个，新增计算 2816 个，输出 1 个。A 与 B 使用同一扩展，仅切换稀疏融合开关。

| 数据 | 统计对象 | 结果 |
|---|---|---|
| [profile.csv](profile.csv) | rank 0 第 9 至 72 步，每步第 24、28、32、36 层共 4 次。target 为目标算子，with_aux 含元数据与恢复，delta 为 B 减 A，saved 相反 | 单次 105.83 → 92.86 µs，下降 12.26%。含辅助操作累计 30.342 → 27.093 ms，64 步均下降 |
| [shapes.csv](shapes.csv) | 11 种输入组合，t 为压缩 Q 行数 135、268 或 269，n 为拼接 KV 行数。model、fresh、solo 分别为原采样、复采和单算子回放 | 64 步共 256 次调用。FP4 打包后 Q 为 [t,32,64]，KV 为 [n,64] |
| [overlap.csv](overlap.csv) | 单独抽检 64 次 T=135 调用，含重复采样，不能代表所有业务形状 | 8640 行平均重合 99.61%，最小 97.07%，无重复索引 |
| [formal.csv](formal.csv) | group 0 为初测，1 至 3 为独立重启复测。每轮预热 256 请求、测 1024 请求。P99 含排队至首 token | 三次复测按组平均吞吐变化 −0.0259%，各窗口 P99 差值平均 +2.88 ms |
| [paired.csv](paired.csv) | 同进程交替，A 和 B 列是 tokens/s，order 为执行顺序 | 四对吞吐平均变化 +0.0743%，与独立重启分开统计 |

目标链缩短约 3.25 ms，仅占 rank 0 的 64 步采样跨度约 0.042%。现有数据支持算子链提速，无法确认整模型稳定提速或排除间接影响。逐步 kernel 时长相加可能包含多流重叠，不等于请求墙钟时间。
