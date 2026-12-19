# 稠密 MQA Top512 的 Golden 校验

[脚本](../../tests/golden_mqa_topk.py) 针对 MXFP4、32 个 Q 头、单 K 头、D=128 的稠密 Prefill。它从随机输入生成参考值，在 NPU 模式同时校验仅 token 和 token 加候选块两种接口。仅用于正确性验证，性能采样见[优化分析](README.md)。

本分支的脚本显式请求全局 token ID，单行 S2 最大为 131088。

## 运行

在仓库根目录运行。CPU 模式只需安装 PyTorch。NPU 模式需先按仓库说明安装匹配的 CANN、torch_npu 和当前分支的 deep_gemm，加载相应环境，选定空闲卡。脚本自身不依赖 DeepSelect 或 DSL。

```bash
python3 tests/golden_mqa_topk.py --save golden.pt
python3 tests/golden_mqa_topk.py --device npu
python3 tests/golden_mqa_topk.py --device npu --s1 8 --s2 4097 --width 8 --ties
python3 tests/golden_mqa_topk.py --device npu --s1 9 --s2 100352 --width 1032
python3 tests/golden_mqa_topk.py --device npu --s1 521 --s2 512 --size 16 --width 16 --start 70003
```

| 选项 | 默认值 | 含义 |
|---|---:|---|
| `--s1`, `--s2` | 17, 8192 | Q 行数、单行长度上限。这里每行从 start 起算，物理 K 长度为 start + S2 |
| `--start` | 0 | 物理 KV 起点，允许非对齐和大于 65535 的偏移 |
| `--size`, `--width` | 8, 2048 | 每块 8 或 16 项，每行输出 8～4096 个块号，宽度需为 8 的倍数 |
| `--seed`, `--ties` | 47, 关闭 | 固定 CPU 输入。开启 ties 后将所有头的权重置零，放大同分边界差异 |
| `--device` | cpu | cpu 检查参考逻辑，npu 额外调用并核对实际算子 |
| `--save` | 不写文件 | 可选的 .pt 输出，保存打包输入、缩放因子、权重、可见长度、期望索引和生成模式 |

成功时打印 PASS 和 diff，校验失败会抛出异常。NPU 模式还要生成一份未融合的 BF16 logits，至少占用约 `2 × S1 × S2` 字节。验证长 K 时建议先缩小 S1。脚本逐行做 CPU 排序，不适合用作耗时基准。

## 参考值如何产生

1. 从 BF16 的 Q、权重和 K 依次采样。每 32 个值共享一个 2 的整数次幂缩放因子，按 E2M1 量化，两个值打包到一个字节，两个 E8M0 缩放因子打包到一个 int16。NPU 输入采用 MN-major 缩放布局。
2. 采用本次测试约定的右下因果端点。行号从 0 开始，除末行外 `end[i] = max(0, S2 - S1 + i)`，末行 `end = S2`，只读区间 `[start, start + end)`。反量化后用 FP32 计算 `score[i,j] = sum_h w[i,h] * relu(dot(Q[i,h], K[j]))`。统计有效位置的 `diff = sum((score - row)^2) / sum(score^2 + row^2)`，两边全零时取 0，要求小于 5e-4。
3. CPU 模式将 FP32 分数转为 BF16 得到 row。NPU 模式的 row 取未融合设备算子的 BF16 logits，先检查上一步的数值误差，再在相同的分数上核验选择逻辑。累加精度会影响临界同分，两个模式的索引可能不同。
4. 对超过预热长度的行，从头两个 BF16 原始位与有效长度构造种子，按 DeepSelect 的 2048 项页序和 128 对齐的尾段构造遍历顺序。参考实现用原始整数取模和稳定全排序，独立于内核的定点余数和筛选实现。先按局部下标升序排列，再转换为全局 token 下标。候选块号始终以序列开头为原点。
5. token 输出为 `[S1,512]`，有效 token 加上 start，补 -1。候选块分数取块内最大值，强制末个非空块入选，即使它正好填满。候选输出为 `[S1,width]`，补 -1。空行全填充。仅 token 路径验证索引范围、去重、顺序、填充和选中分数多重集。双输出路径对 token 及块号逐元素精确比对，含同分选择。

## 边界回归

运行 `python3 tests/test_dense_qli_bounds.py`。该脚本直接使用未融合 BF16 分数检验融合输出，覆盖跨 64K 起点、空行、末块和尾部不足一轮的情形。它验证有序、无重复、分数及填充。上面的 Golden 脚本另有逐元素检查。
