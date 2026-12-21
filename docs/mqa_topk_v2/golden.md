# 稠密 MQA + TopK 的 CPU 和 NPU Golden

本目录对应 [qli-qqy-final · 7ea0beb](https://github.com/hualunjun/DeepGEMM-Ascend/commit/7ea0bebb2167e0753467bb210ef207e45877897c)。范围为稠密 MXFP4 Prefill、32 个 Q 头、单 K 头、头维 128、Top512、局部索引。普通层及候选源层分开验证，模型侧的偏移恢复、Paged Decode 和稀疏路径不在这里执行。

| 需求 | 脚本 | 说明 |
|---|---|---|
| 没有 NPU，想从量化输入复现公式、排序和块号 | [CPU Golden](../../tests/golden_mqa_topk_cpu.py) | [量化、反量化、分数、页序和输出逐行说明](golden_cpu.md) |
| 在设备上生成未融合参考或对照融合算子 | [NPU Golden](../../tests/golden_mqa_topk_npu.py) | [设备布局、阈值、DeepSelect 和交叉验证逐行说明](golden_npu.md) |
| 检查手算结果、空行、同分与反例 | [7 个 CPU 单测](../../tests/test_golden_mqa_topk.py) | [实测记录](golden_validation.md) |

## 运行

从仓库根目录执行。两份脚本均使用 Python 3.10 或更高版本，请保留断言。CPU 版只需 PyTorch。NPU 版还需配置 CANN、torch_npu、当前版本的 DeepGEMM，以及带 Ascend 后端的 [DeepSelect · e90f113](https://github.com/deepseek-ai/DeepSelect/tree/e90f113014a2b8ad49082ecc4829c4511b1e9c13)。按实际空闲设备设置 ASCEND_RT_VISIBLE_DEVICES，进程内默认用逻辑 0 号卡。

```bash
python3 tests/test_golden_mqa_topk.py -v
python3 tests/golden_mqa_topk_cpu.py --save cpu.pt
python3 tests/golden_mqa_topk_npu.py --save npu.pt
python3 tests/golden_mqa_topk_npu.py --reference-only --save unfused.pt
python3 tests/golden_mqa_topk_npu.py --s1 8 --s2 4097 --width 8 --ties
python3 tests/golden_mqa_topk_npu.py --s1 7 --s2 131088 --start 70003
```

默认 NPU 命令先跑未融合参考，通过 CPU 交叉检查后，再分别调用两条待测路径。加上 `--reference-only` 会跳过融合调用。两种命令的保存内容都来自参考路径。若没有安装 DeepSelect，仍可使用[旧入口](../../tests/golden_mqa_topk.py)的 `--device npu`，这会用设备计算分数、CPU 做选择并核对融合输出，日志打印 `selector=cpu`。原来的 `--device cpu` 同样保留。

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--s1`、`--s2` | 17、8192 | 查询行数和单行可见长度上限，均为正整数 |
| `--start` | 0 | 打包 K 的物理偏移。生成器分配 start + S2 行，物理终点最多为 INT32_MAX |
| `--size` | 8 | 每个候选块含 8 或 16 个 token，单行最多 32768 块 |
| `--width` | 2048 | 每行返回多少个块号，取 8～4096 的 8 的倍数 |
| `--seed`、`--ties` | 47、关闭 | 固定输入。开启 ties 会把所有头权重置零 |
| `--save` | 关闭 | 保存可直接在 CPU 上读取的 .pt 文件 |

## 算法和张量契约

查询行 i 使用区间 `[starts[i], ends[i])`，有效长度 n 为两者之差。按此次 RightDownCausal 约定，前 S1−1 行的 n 为 `max(0, S2-S1+i)`，末行取 S2。举例，S1=4、S2=10、start=7 时，可见数为 [6,7,8,10]，物理终点为 [13,14,15,17]。每一行的局部位置 0 都表示物理 K 的第 7 行。

对每个有效局部列 j，先在 128 维上求点积，再在 32 个头上做加权和。

```text
score[i,j] = sum_h weights[i,h] * max(0, dot(Q[i,h], K[starts[i] + j]))
block[b]   = max(score[i, b*size : min((b+1)*size, n)])
```

选择前将分数表示为 BF16。普通 token 的临界同分按物理列顺序裁决。双输出 token 和块号按 DeepSelect 的访问顺序裁决，二者分别用自己的有效长度和分数生成页序。最后一个非空块必须入选，完整末块同样适用。所有有效下标升序且不重复。空行没有必选块。

| 文件字段 | dtype 与逻辑形状 | 含义 |
|---|---|---|
| q、q_sf | int8 [S1,32,64]、int16 [S1,32,2] | 两个 E2M1 合一字节，两个 E8M0 合一个尺度字 |
| kv、kv_sf | int8 [packed_K,64]、int16 [packed_K,2] | 共享的量化 K 与尺度 |
| weights | BF16 [S1,32] | 每个头的带符号权重 |
| starts、ends | int32 [S1] | 物理起点与排他终点，实际计算按行读取 |
| token_only | int32 [S1,512] | 普通层参考，尾部为 INT32_MAX |
| tokens | int32 [S1,512] | 双输出的 token 参考，尾部为 INT32_MAX |
| blocks | int32 [S1,width] | 双输出的局部块号，尾部为 −1 |
| start、max_seqlen_k、block_size、width、source | 标量或字符串 | 生成配置和分数来源，source 为 cpu 或 npu |

用下面的命令读取文件。若希望恢复物理 token 下标，只对有效 token 加上对应的 starts。块号永远保留局部坐标。

```python
import torch

data = torch.load("npu.pt", map_location="cpu", weights_only=True)
ids = data["tokens"].long()
physical = torch.where(ids == torch.iinfo(torch.int32).max, -1, ids + data["starts"][:, None])
print(data["token_only"][0, :8], physical[0, :8], data["blocks"][0, :8])
```

## 如何判断正确性

- **分数**。CPU 对实际字节反量化，用 FP32 计算参考分数 x。NPU 未融合分数为 y。在所有有效列上计算 `sum((x-y)^2) / sum(x^2+y^2)`，分母为零时取 0，要求小于 5e-4。无效列不得参与比较。
- **选择**。以同一份 BF16 设备分数为输入，CPU 稳定排序与设备未融合选择的三个张量必须逐元素相等。随后两条融合调用也必须与未融合参考逐元素相等。索引容差为零。
- **跨设备文件**。CPU 和 NPU 各自计算的分数在截断边界可能有舍入差异。直接比较两份 .pt 里的索引会混入这个影响。若目标是验收融合实现，应使用 NPU 脚本的默认模式。具体差异见[实测](golden_validation.md)。

CPU 按行做完整稳定排序。NPU 参考将选择部分限制为每批最多 32 行，但仍需完整的未融合 BF16 分数。4K × 128K 仅该矩阵约占 1 GiB，另有临时张量和 CPU 对照。两个脚本均用于正确性检查，不宜将运行时间当作融合 kernel 耗时。
