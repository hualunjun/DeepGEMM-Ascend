# 全局索引版本验证记录

全局分支的调用方在受支持的形状上显式请求全局索引，测试覆盖 131088 的普通输出和候选输出。候选块号仍为序列内编号。本次八卡模型性能测试只覆盖相对索引版本，尚无本分支的整模吞吐与首 token 对照数据。

## token 顺序与候选块编号

全局模式仅对有效 token 加上本行 KV 起点，末尾用 `-1` 填充。例如行起点为 70003，局部 token 为 `[2, 9, 11]`，全局结果为 `[70005, 70012, 70014]`。同一行加固定偏移不改变顺序。普通输出和双输出的有效 token 都按位置严格递增，候选块继续使用严格递增的局部块号，尾部填 `-1`。升序约定只针对有效段。同分时选择哪些 ID 与输出按什么顺序排列是两个独立问题。

未融合模型在 [Top512](https://github.com/hualunjun/Ascend-Cloud-CI/blob/d5f0ae7ffd29e89bfe091fac22071ff63505282f/deepinfer/model_executor/models/v4_modules/index_attn.py#L505-L516) 和[候选块](https://github.com/hualunjun/Ascend-Cloud-CI/blob/d5f0ae7ffd29e89bfe091fac22071ff63505282f/deepinfer/model_executor/models/v4_modules/index_attn.py#L258-L268)选择时传入 `sorted=False` 与 `sorted_index=True`，按索引升序输出。[稀疏 MQA 元数据](https://github.com/hualunjun/DeepGEMM-Ascend/blob/438f4a04a9e61e0ff1ba5d863506d7c66a5c32c2/csrc/apis/attention.hpp#L545-L556) 要求有效块号严格递增、无重复且在范围内。

本分支只验证了下表中的算子和模型接入单测。[相对版八卡 TTFT](https://github.com/hualunjun/DeepGEMM-Ascend/blob/qli-qqy-final-comment/docs/mqa_topk_v2/ttft-and-order.md) 与[历史混合索引实验](https://github.com/hualunjun/DeepGEMM-Ascend/blob/qli-qqy-final-comment/docs/mqa_topk_v2/history/README.md) 分别记录其他配置，不用于推断本分支的整模耗时。

## 构建与回归

本次算子分支 `438f4a0` 和模型分支 `d5f0ae7` 分别编译扩展和检查调度。运行环境为 Ascend 950DT、CANN 9.3.0、Python 3.12、torch 2.13.0、torch_npu 2.13.0。独立扩展的 SHA-256 为 `b599a05e93ddc1d1c7a95af31c4a1643487d36cddd57cdfa3c20a15372e38c0e`。

### 单算子边界

`tests/test_dense_qli_bounds.py` 共通过 14 组。块长 0 表示仅输出 token。每组都含空行、同分，以及有效长度 1、511、513 的短行。长序列同时构造 70003 起点和超过单行上限的拼接 K。按未融合设备 BF16 分数核对所选分数多重集、索引顺序、唯一性、范围及填充值。候选按块取最大值，最后一个非空块强制入选。这里未要求同分项逐 ID 一致。

| 输出 | 行上限 | 块长 | Q | Scale | 结果 |
|---|---:|---:|---:|---|---|
| 相对 | 131088 | 8 | 135 | 行主序 | 通过 |
| 相对 | 131088 | 16 | 13 | MN-major | 通过 |
| 相对 | 131073 | 8 | 17 | 行主序 | 通过 |
| 相对 | 131089 | 8 | 7 | 行主序 | 通过 |
| 相对 | 131072 | 8 | 7 | 行主序 | 通过 |
| 相对 | 65536 | 8 | 7 | 行主序 | 通过 |
| 相对 | 16384 | 8 | 7 | MN-major | 通过 |
| 相对 | 8192 | 8 | 7 | 行主序 | 通过 |
| 相对 | 65544 | 0 | 135 | 行主序 | 通过 |
| 全局 | 131088 | 8 | 135 | 行主序 | 通过 |
| 全局 | 131088 | 16 | 13 | MN-major | 通过 |
| 全局 | 65544 | 0 | 135 | 行主序 | 通过 |
| 全局 | 65536 | 0 | 7 | MN-major | 通过 |
| 全局 | 131088 | 0 | 7 | 行主序 | 通过 |

### Golden 与模型单测

在上述独立扩展上运行配套 `tests/golden_mqa_topk.py --device npu`，块长 8、输出 2048 个块号。双输出逐元素核对 token 与候选块，普通输出核对选中分数。diff 为设备 logits 与 CPU 参考值的平方误差和除以两侧平方和，阈值 5e-4。

| Q × 行上限 | 物理起点 | 全同分 | diff | 结果 |
|---|---:|---|---:|---|
| 9x8193 | 70003 | 否 | 1.31e-05 | 通过 |
| 17x9 | 0 | 是 | 0 | 通过 |
| 7x131088 | 70003 | 否 | 1.55e-05 | 通过 |

在模型环境运行 `tests/unit/test_ascend_v4_fusions.py`，47 个测试通过。测试容器报告 36 条警告，包括未注册的 benchmark 标记、平台导入及 JIT 弃用或兼容提示。另在 CPU 上提取稠密路径函数进行 28 项调度检查。模型单测用模拟扩展核验开关、参数传递、起点及填充，设备算子单独验证。
