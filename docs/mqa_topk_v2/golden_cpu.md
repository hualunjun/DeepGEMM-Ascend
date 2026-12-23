# CPU Golden 逐行说明

[回到校验指南](golden.md) · [CPU 源码](../../tests/golden_mqa_topk_cpu.py) · [NPU 对照](golden_npu.md)

CPU 版只依赖 PyTorch。它将打包后的 MXFP4 输入反量化为 FP32，逐行计算各头点积，先做 ReLU，再用 BF16 权重的 FP32 值加权求和。每个局部位置的分数在选择前只转一次 BF16。

```bash
python3 tests/golden_mqa_topk_cpu.py --s1 17 --s2 8192 --save cpu.pt
python3 tests/test_golden_mqa_topk.py -v
```

### 如何读输出

返回普通层的 `token_only`、候选源层的 `tokens` 和 `blocks`。两种 token 输出都优先保留较早的同分列。全零行长为 8194 时，两者均取 0～511。块长 8、行长 131072、输出宽 2048 的全零行，保留 0～2046 和 16383。最后一个非空块始终占一个名额。

若每块 8 项且本行有 65 项，共有 9 块。设分数随下标递减，宽度为 8。最后的块 8 必保留，返回 0～6 和 8。把长度改成 72 时末块恰好满 8 项，仍返回相同块号。

## 逐行说明

点击行号可跳转到对应源码。

### 常量与数据类型

| 行 | 源码 | 说明 |
|---:|---|---|
| [1](../../tests/golden_mqa_topk_cpu.py#L1) | `"""PyTorch CPU golden for local MXFP4 MQA Top512 with optional block output."""` | 说明验证范围为稠密局部索引、MXFP4、Top512 和可选的候选块。 |
| [2](../../tests/golden_mqa_topk_cpu.py#L2) | `import argparse` | 为两份脚本提供统一的命令行参数解析。 |
| [3](../../tests/golden_mqa_topk_cpu.py#L3) | `from pathlib import Path` | 把保存路径解析成 Path 对象，由 torch.save 直接接收。 |
| [5](../../tests/golden_mqa_topk_cpu.py#L5) | `import torch` | 只导入 PyTorch，CPU 路径不要求 CANN 或 DeepGEMM。 |
| [7](../../tests/golden_mqa_topk_cpu.py#L7) | `PAD = torch.iinfo(torch.int32).max` | 取 int32 最大值 2147483647，填充有效 token 不足 512 的尾部。 |
| [8](../../tests/golden_mqa_topk_cpu.py#L8) | `TOPK = 512` | 固定每行 token 输出宽度，和候选块输出宽度相互独立。 |

### 将 BF16 输入打包为 MXFP4

| 行 | 源码 | 说明 |
|---:|---|---|
| [11](../../tests/golden_mqa_topk_cpu.py#L11) | `def pack(x):` | 参数 x 的末维为 128，前面的维度保留为 token 和头。 |
| [12](../../tests/golden_mqa_topk_cpu.py#L12) | `"""Encode groups of 32 values as signed E2M1 with shared E8M0 scales."""` | 一个 E2M1 数用 4 位表示，每 32 个数共享一个 8 位指数。 |
| [13](../../tests/golden_mqa_topk_cpu.py#L13) | `groups = x.float().reshape(*x.shape[:-1], -1, 32)` | 先转 FP32，末维拆成 4 组，每组 32 项。 |
| [14](../../tests/golden_mqa_topk_cpu.py#L14) | `exp = (groups.abs().amax(-1).clamp_min(1e-4) / 6).log2().ceil()` | 组最大绝对值至少按 1e-4 处理，避免全零组取对数。除以 E2M1 上界 6 后向上取整得到最小可用的二进制指数。 |
| [15](../../tests/golden_mqa_topk_cpu.py#L15) | `scaled = groups / exp.exp2().unsqueeze(-1)` | 用 2 的 exp 次幂缩放整组，末尾的单例维让同一尺度广播到 32 项。 |
| [16](../../tests/golden_mqa_topk_cpu.py#L16) | `bins = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.])` | 列出 8 个可表示幅值之间的 7 个分界点。 |
| [17](../../tests/golden_mqa_topk_cpu.py#L17) | `mag = torch.bucketize(scaled.abs(), bins)` | 默认 right=False，恰在分界点的数落到较小的幅值，和仓库量化测试一致。 |
| [18](../../tests/golden_mqa_topk_cpu.py#L18) | `sign = (scaled < 0) & (mag != 0)` | 只有幅值编码非零时才保留负号，避免把小负数打包成负零。 |
| [19](../../tests/golden_mqa_topk_cpu.py#L19) | `codes = (mag \| (sign.long() << 3)).byte().reshape_as(x)` | 左移到第 3 位放符号，低 3 位留给幅值，再恢复原张量形状。 |
| [20](../../tests/golden_mqa_topk_cpu.py#L20) | `data = codes[..., ::2] \| (codes[..., 1::2] << 4)` | 偶数列占低四位，奇数列占高四位。每个头的 128 项变为 64 字节。 |
| [21](../../tests/golden_mqa_topk_cpu.py#L21) | `sf = (exp + 127).short()` | E8M0 指数加上 127 偏置，先用 int16 容纳后续移位。 |
| [22](../../tests/golden_mqa_topk_cpu.py#L22) | `return data.view(torch.int8), sf[..., ::2] \| (sf[..., 1::2] << 8)` | 数据字节按 int8 解释，相邻两个指数按低字节在前合成 int16，每头得到两个尺度字。 |

### 从算子实际接收的字节解码

| 行 | 源码 | 说明 |
|---:|---|---|
| [25](../../tests/golden_mqa_topk_cpu.py#L25) | `def unpack(data, sf):` | 使用打包数据与尺度作为输入，独立检验打包后的值。 |
| [26](../../tests/golden_mqa_topk_cpu.py#L26) | `"""Decode the actual bytes handed to the device, including signed int16 scales."""` | 尺度字可能为负，解码时只关心每一半的原始字节。 |
| [27](../../tests/golden_mqa_topk_cpu.py#L27) | `raw = data.byte()` | 将 int8 转回无符号字节，确保右移不会复制符号位。 |
| [28](../../tests/golden_mqa_topk_cpu.py#L28) | `codes = torch.stack((raw & 15, raw >> 4), -1).flatten(-2).long()` | 先低后高拆出两个半字节，再恢复到 128 项，long 用于索引查表。 |
| [29](../../tests/golden_mqa_topk_cpu.py#L29) | `levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])` | 给出 0～7 与 E2M1 正幅值的对应关系。 |
| [30](../../tests/golden_mqa_topk_cpu.py#L30) | `values = levels[codes & 7] * (1 - 2 * (codes >> 3))` | 低三位查表，符号位 0 和 1 分别乘以 +1 和 −1。 |
| [31](../../tests/golden_mqa_topk_cpu.py#L31) | `exps = torch.stack((sf & 255, (sf >> 8) & 255), -1).flatten(-2)` | 取出低 8 位和高 8 位。高半字右移后再与 255 做按位与，清掉符号扩展。 |
| [32](../../tests/golden_mqa_topk_cpu.py#L32) | `scales = (exps.float() - 127).exp2().repeat_interleave(32, dim=-1)` | 去掉偏置并还原 2 的幂。每个尺度沿最后一维连续复制 32 次。 |
| [33](../../tests/golden_mqa_topk_cpu.py#L33) | `return values * scales.reshape_as(values)` | 让尺度与 Q 或 K 的 128 项逐个相乘，输出 FP32。 |

### 生成复现输入和可见区间

| 行 | 源码 | 说明 |
|---:|---|---|
| [36](../../tests/golden_mqa_topk_cpu.py#L36) | `def make_case(args):` | 输入来自两份脚本共用的解析器。输出字典也是计算函数的输入契约。 |
| [37](../../tests/golden_mqa_topk_cpu.py#L37) | `rng = torch.Generator().manual_seed(args.seed)` | 独立 CPU 生成器固定随机序列，调用方的全局随机状态不会被改动。 |
| [38](../../tests/golden_mqa_topk_cpu.py#L38) | `def rand(*shape):` | 将源张量形状作为可变长度参数传入。 |
| [39](../../tests/golden_mqa_topk_cpu.py#L39) | `return torch.randn(*shape, generator=rng, dtype=torch.bfloat16)` | 使用同一个生成器按 BF16 直接采样，保持和历史网格相同的取样顺序。 |
| [41](../../tests/golden_mqa_topk_cpu.py#L41) | `q, q_sf = pack(rand(args.s1, 32, 128))` | 首先生成 Q，逻辑形状为 [S1,32,128]。 |
| [42](../../tests/golden_mqa_topk_cpu.py#L42) | `weights = rand(args.s1, 32)` | 然后生成每行每头的 BF16 权重，允许有负权重。 |
| [43](../../tests/golden_mqa_topk_cpu.py#L43) | `kv, kv_sf = pack(rand(args.start + args.s2, 128))` | 最后生成单头 K。额外分配 start 行前缀，确保从非零地址开始时仍可读满 S2 项。 |
| [44](../../tests/golden_mqa_topk_cpu.py#L44) | `if args.ties:` | ties 用来构造所有位置都在选择边界并列的输入。 |
| [45](../../tests/golden_mqa_topk_cpu.py#L45) | `weights.zero_()` | 清零全部头权重，保留 Q 和 K 的量化与打包过程。 |
| [46](../../tests/golden_mqa_topk_cpu.py#L46) | `lengths = (torch.arange(args.s1, dtype=torch.int32) + args.s2 - args.s1).clamp_min(0)` | 零基第 i 行先按 max(0,S2−S1+i) 得到可见数量。S1 大于 S2 时前部有空行。 |
| [47](../../tests/golden_mqa_topk_cpu.py#L47) | `lengths[-1] = args.s2` | 末行覆盖为 S2。S1 为 1 时也执行末行规则。 |
| [48](../../tests/golden_mqa_topk_cpu.py#L48) | `starts = torch.full_like(lengths, args.start)` | 保存每行在物理 KV 中的起始位置。生成器使用统一起点，计算函数支持逐行起点。 |
| [49](../../tests/golden_mqa_topk_cpu.py#L49) | `return dict(q=q, q_sf=q_sf, kv=kv, kv_sf=kv_sf, weights=weights, starts=starts,` | 打包 Q、K、两组尺度、权重和物理起点，均留在 CPU。 |
| [50](../../tests/golden_mqa_topk_cpu.py#L50) | `ends=starts + lengths, max_seqlen_k=args.s2, block_size=args.size, width=args.width)` | ends 是排他结束下标，max_seqlen_k 为每行上限。块长 size 与返回块数 width 分开记录。 |

### 逐行计算 MQA 分数

| 行 | 源码 | 说明 |
|---:|---|---|
| [53](../../tests/golden_mqa_topk_cpu.py#L53) | `def score_rows(case):` | 生成器每次只生成一行分数，避免在 CPU 上常驻 S1×S2 的完整分数矩阵。 |
| [54](../../tests/golden_mqa_topk_cpu.py#L54) | `"""Yield only valid FP32 scores, with column zero at each row's KV start."""` | 返回项在本行从零编号，局部列 0 对应物理起点。 |
| [55](../../tests/golden_mqa_topk_cpu.py#L55) | `q = unpack(case['q'], case['q_sf'])` | 解码所有查询，得到 [S1,32,128]。 |
| [56](../../tests/golden_mqa_topk_cpu.py#L56) | `k = unpack(case['kv'], case['kv_sf'])` | 解码单头 K，供同一行的 32 个 Q 头共享。 |
| [57](../../tests/golden_mqa_topk_cpu.py#L57) | `for i, (start, end) in enumerate(zip(case['starts'].tolist(), case['ends'].tolist(), strict=True)):` | 逐行读取两个边界，strict=True 会拒绝起点和终点行数不等的输入。 |
| [58](../../tests/golden_mqa_topk_cpu.py#L58) | `if not 0 <= start <= end <= len(k) or end - start > case['max_seqlen_k']:` | 只允许合法半开区间，且有效数量不能超过分配给单行的长度。 |
| [59](../../tests/golden_mqa_topk_cpu.py#L59) | `raise ValueError(f'invalid KV range at row {i}')` | 把错误定位到行号，避免负下标或越界切片被 Python 静默处理。 |
| [60](../../tests/golden_mqa_topk_cpu.py#L60) | `dots = q[i] @ k[start:end].T` | [32,128] 乘 [128,n]，得到 32 个头对 n 个可见位置的点积。 |
| [61](../../tests/golden_mqa_topk_cpu.py#L61) | `yield (dots.relu() * case['weights'][i, :, None].float()).sum(0)` | 每头先截断负点积，再广播乘以本行的 32 个权重，沿头维求和。空行得到空向量。 |

### 稳定选择与填充

| 行 | 源码 | 说明 |
|---:|---|---|
| [64](../../tests/golden_mqa_topk_cpu.py#L64) | `def select(scores, k, pad):` | 对一行有效的 BF16 分数选取前 k 名。 |
| [65](../../tests/golden_mqa_topk_cpu.py#L65) | `"""Stable BF16 ranking keeps the earliest columns at the cutoff."""` | 相同分数保留原列顺序。 |
| [66](../../tests/golden_mqa_topk_cpu.py#L66) | `n = scores.numel()` | 读取有效项数，空行在这里得到零。 |
| [67](../../tests/golden_mqa_topk_cpu.py#L67) | `out = torch.full((k,), pad, dtype=torch.int32)` | 先分配固定宽度并填满对应哨兵值。 |
| [68](../../tests/golden_mqa_topk_cpu.py#L68) | `if n <= k:` | 长度不超过 k 时每一项都必须入选。 |
| [69](../../tests/golden_mqa_topk_cpu.py#L69) | `out[:n] = torch.arange(n)` | 直接写入 0 到 n−1，尾部保留原有填充。 |
| [70](../../tests/golden_mqa_topk_cpu.py#L70) | `return out` | 包括空行在内的短行无需读取种子，也无需排序。 |
| [71](../../tests/golden_mqa_topk_cpu.py#L71) | `bits = scores.contiguous().view(torch.int16).int() & 65535` | 按原始 16 位读取 BF16，扩为 int32 后取低 16 位，消除符号扩展。 |
| [72](../../tests/golden_mqa_topk_cpu.py#L72) | `keys = torch.where(bits >= 32768, bits, bits ^ 32767)` | 负数键保留原位，非负数翻转低 15 位。键越小分数越高，+0 排在 −0 前。 |
| [73](../../tests/golden_mqa_topk_cpu.py#L73) | `winners = keys.argsort(stable=True)[:k]` | 对分数键做稳定升序排序，取最小的 k 个键对应的下标。 |
| [74](../../tests/golden_mqa_topk_cpu.py#L74) | `return winners.sort().values.int()` | 已选成员按局部位置升序输出。 |

### 普通和候选源两种输出

| 行 | 源码 | 说明 |
|---:|---|---|
| [77](../../tests/golden_mqa_topk_cpu.py#L77) | `def reference_row(scores, width, size):` | 输入必须是单行有效 BF16 分数，size 为块长，width 为块号输出宽度。 |
| [78](../../tests/golden_mqa_topk_cpu.py#L78) | `"""Return ordinary tokens, dual-output tokens and candidate block IDs."""` | 返回三项，用于分开比较普通层和候选源层。 |
| [79](../../tests/golden_mqa_topk_cpu.py#L79) | `tokens = select(scores, TOPK, PAD)` | 两条路径共用一次 Top512 选择。 |
| [80](../../tests/golden_mqa_topk_cpu.py#L80) | `blocks = scores.new_empty((scores.numel() + size - 1) // size)` | 有效块数为 ceil(n/size)，从分数张量继承 dtype。 |
| [81](../../tests/golden_mqa_topk_cpu.py#L81) | `if blocks.numel():` | 跳过空行，防止在空数组上写最后一项。 |
| [82](../../tests/golden_mqa_topk_cpu.py#L82) | `end = (blocks.numel() - 1) * size` | 最后一个非空块起点以前是完整的普通块。 |
| [83](../../tests/golden_mqa_topk_cpu.py#L83) | `if end:` | 仅有一块时没有普通块，直接处理末块。 |
| [84](../../tests/golden_mqa_topk_cpu.py#L84) | `maxima = scores[:end].reshape(-1, size).amax(1)` | 按 size 项一组取最大分数，每个块单独归约。 |
| [85](../../tests/golden_mqa_topk_cpu.py#L85) | `blocks[:-1] = maxima.clamp_max(torch.finfo(scores.dtype).max)` | 普通块上限截到最大有限值，给末块保留唯一的正无穷优先级。 |
| [86](../../tests/golden_mqa_topk_cpu.py#L86) | `blocks[-1] = torch.inf` | 强制最后一个非空块入选，整块与不足一块的情形相同。 |
| [87](../../tests/golden_mqa_topk_cpu.py#L87) | `return tokens.clone(), tokens, select(blocks, width, -1)` | 返回两份 token 结果和按同样规则选出的候选块。 |

### 独立检查索引合法性与分数

| 行 | 源码 | 说明 |
|---:|---|---|
| [90](../../tests/golden_mqa_topk_cpu.py#L90) | `def check_scores(ids, scores, pad):` | 用 PyTorch 的数值 TopK 复核选择，不依赖页排列算法。 |
| [91](../../tests/golden_mqa_topk_cpu.py#L91) | `"""Check the selected score multiset independently of the tie policy."""` | 此处比较选中分数及其重复次数，允许并列项有不同下标。 |
| [92](../../tests/golden_mqa_topk_cpu.py#L92) | `count = min(ids.numel(), scores.numel())` | 实际应有的有效数量取输入长度与输出宽度中较小者。 |
| [93](../../tests/golden_mqa_topk_cpu.py#L93) | `valid = ids[:count].long()` | 只把有效前缀转换为 long 用作索引，不能把哨兵当作数组下标。 |
| [94](../../tests/golden_mqa_topk_cpu.py#L94) | `assert ids.dtype == torch.int32 and (ids[count:] == pad).all()` | 输出必须为 int32，尾部的每个值都必须等于约定填充。 |
| [95](../../tests/golden_mqa_topk_cpu.py#L95) | `assert ((valid >= 0) & (valid < scores.numel())).all()` | 同时检查下界与上界，拒绝负下标和越界列。 |
| [96](../../tests/golden_mqa_topk_cpu.py#L96) | `assert (valid[1:] > valid[:-1]).all()` | 严格递增同时保证有序且无重复，零项和一项自然满足。 |
| [97](../../tests/golden_mqa_topk_cpu.py#L97) | `got = scores[valid].float().sort(descending=True).values` | 按返回下标重新取分数，转 FP32 并按数值降序排列。 |
| [98](../../tests/golden_mqa_topk_cpu.py#L98) | `torch.testing.assert_close(got, scores.float().topk(count).values, atol=0, rtol=0)` | 与全行的前 count 个最大分数零容差比较，可检出漏选及重复选择。 |
| [101](../../tests/golden_mqa_topk_cpu.py#L101) | `def cpu_golden(case):` | CPU 公开入口，接受 make_case 的字典，返回三个二维结果。 |
| [102](../../tests/golden_mqa_topk_cpu.py#L102) | `rows = []` | 逐行收集索引，不保留每行的点积中间量。 |
| [103](../../tests/golden_mqa_topk_cpu.py#L103) | `size = case['block_size']` | 读取每块的 token 数，供独立重算块分数使用。 |
| [104](../../tests/golden_mqa_topk_cpu.py#L104) | `for scores in score_rows(case):` | 遍历 CPU FP32 分数，物理起点已经在切片时处理。 |
| [105](../../tests/golden_mqa_topk_cpu.py#L105) | `row = scores.bfloat16()` | 转 BF16 后再做选择，模拟算子的评分精度边界。 |
| [106](../../tests/golden_mqa_topk_cpu.py#L106) | `assert torch.isfinite(row).all()` | 拒绝有效区内的非有限输入，避免 NaN 混入排序键。 |
| [107](../../tests/golden_mqa_topk_cpu.py#L107) | `plain, tokens, blocks = reference_row(row, case['width'], size)` | 生成普通 token、双输出 token 和候选块号。 |
| [108](../../tests/golden_mqa_topk_cpu.py#L108) | `check_scores(plain, row, PAD)` | 用数值 TopK 检验普通 token 的有效集合。 |
| [109](../../tests/golden_mqa_topk_cpu.py#L109) | `check_scores(tokens, row, PAD)` | 对双输出 token 独立执行相同的合法性检查。 |
| [110](../../tests/golden_mqa_topk_cpu.py#L110) | `padded = torch.nn.functional.pad(row.float(), (0, -row.numel() % size), value=-torch.inf)` | 对不满一块的行在右侧补负无穷，确保全负行也不受填充干扰。 |
| [111](../../tests/golden_mqa_topk_cpu.py#L111) | `maxima = padded.reshape(-1, size).amax(1)` | 这次把末块也放进归约，独立复核前面的块划分。 |
| [112](../../tests/golden_mqa_topk_cpu.py#L112) | `if maxima.numel():` | 空行没有末块，需要跳过提权。 |
| [113](../../tests/golden_mqa_topk_cpu.py#L113) | `maxima[-1] = torch.inf` | 非空行强制末块得分为正无穷。 |
| [114](../../tests/golden_mqa_topk_cpu.py#L114) | `check_scores(blocks, maxima, -1)` | 检验块索引的排序、取值范围、−1 填充和选中分数。 |
| [115](../../tests/golden_mqa_topk_cpu.py#L115) | `rows.append((plain, tokens, blocks))` | 把本行三种结果作为一组保存。 |
| [116](../../tests/golden_mqa_topk_cpu.py#L116) | `return tuple(torch.stack(col) for col in zip(*rows))` | 将每一类输出分别按行堆叠，得到两个 [S1,512] 和一个 [S1,width]。 |

### 参数、保存与执行入口

| 行 | 源码 | 说明 |
|---:|---|---|
| [119](../../tests/golden_mqa_topk_cpu.py#L119) | `def arguments(device, argv=None):` | 两个程序共用参数解析器。device 由各自入口确定。 |
| [120](../../tests/golden_mqa_topk_cpu.py#L120) | `parser = argparse.ArgumentParser(description=f'MXFP4 MQA Top512 {device} golden')` | 帮助信息中标明使用的设备模式。 |
| [121](../../tests/golden_mqa_topk_cpu.py#L121) | `parser.add_argument('--s1', type=int, default=17)` | S1 控制整批查询行数，默认 17。 |
| [122](../../tests/golden_mqa_topk_cpu.py#L122) | `parser.add_argument('--s2', type=int, default=8192)` | S2 控制单行 KV 上限，默认 8192。 |
| [123](../../tests/golden_mqa_topk_cpu.py#L123) | `parser.add_argument('--size', type=int, choices=[8, 16], default=8)` | 可选块长 8 或 16，和双输出接口的限制一致。 |
| [124](../../tests/golden_mqa_topk_cpu.py#L124) | `parser.add_argument('--width', type=int, default=2048)` | 每行返回的候选块号数量默认 2048。 |
| [125](../../tests/golden_mqa_topk_cpu.py#L125) | `parser.add_argument('--start', type=int, default=0)` | 指定物理偏移，只改变读地址，返回值始终保持局部坐标。 |
| [126](../../tests/golden_mqa_topk_cpu.py#L126) | `parser.add_argument('--seed', type=int, default=47)` | 固定生成器种子，默认 47，便于和先前网格复测共用输入。 |
| [127](../../tests/golden_mqa_topk_cpu.py#L127) | `parser.add_argument('--ties', action='store_true', help='set all head weights to zero')` | 开启全同分样例，检查截断位置的并列处理。 |
| [128](../../tests/golden_mqa_topk_cpu.py#L128) | `parser.add_argument('--save', type=Path)` | 指定可选的 .pt 文件路径，默认只验证。 |
| [129](../../tests/golden_mqa_topk_cpu.py#L129) | `if device == 'npu':` | 只有 NPU 入口提供跳过融合调用的开关。 |
| [130](../../tests/golden_mqa_topk_cpu.py#L130) | `parser.add_argument('--reference-only', action='store_true', help='skip the fused operators')` | 启用时仍会交叉核对未融合参考和 CPU 选择，便于单独生成基准。 |
| [131](../../tests/golden_mqa_topk_cpu.py#L131) | `args = parser.parse_args(argv)` | 解析显式参数列表或命令行，便于单测按组调用。 |
| [132](../../tests/golden_mqa_topk_cpu.py#L132) | `if not __debug__:` | 检查 Python 是否把 assert 优化掉。 |
| [133](../../tests/golden_mqa_topk_cpu.py#L133) | `parser.error('run without -O so that all checks are enabled')` | 拒绝以 -O 模式报告误导性的成功结果。 |
| [134](../../tests/golden_mqa_topk_cpu.py#L134) | `if min(args.s1, args.s2) < 1 or not 8 <= args.width <= 4096 or args.width % 8:` | 校验正数形状与候选输出宽度，宽度要求为 8 的倍数。 |
| [135](../../tests/golden_mqa_topk_cpu.py#L135) | `parser.error('positive S1/S2 and a width divisible by 8 in [8, 4096] are required')` | 对不合法的形状给出允许范围并退出。 |
| [136](../../tests/golden_mqa_topk_cpu.py#L136) | `if args.start < 0 or args.start + args.s2 > PAD or args.s2 > 32768 * args.size:` | 物理终点必须能用 int32 表示，单行最多允许 32768 块。 |
| [137](../../tests/golden_mqa_topk_cpu.py#L137) | `parser.error('invalid packed KV bounds or too many candidate blocks')` | 在分配内存前拒绝错误起点或越界行长。 |
| [138](../../tests/golden_mqa_topk_cpu.py#L138) | `return args` | 将校验通过的参数交还调用方。 |
| [141](../../tests/golden_mqa_topk_cpu.py#L141) | `def save(args, case, source, plain, tokens, blocks):` | 统一 CPU 与 NPU 保存字段，区分生成来源。 |
| [142](../../tests/golden_mqa_topk_cpu.py#L142) | `if args.save:` | 未指定保存路径时不写文件。 |
| [143](../../tests/golden_mqa_topk_cpu.py#L143) | `torch.save(dict(**case, start=args.start, source=source, token_only=plain,` | 保存完整输入、共同起点、生成设备和普通 token 参考值。 |
| [144](../../tests/golden_mqa_topk_cpu.py#L144) | `tokens=tokens, blocks=blocks), args.save)` | tokens 和 blocks 是双输出的两个参考张量，保留原脚本字段名。 |
| [147](../../tests/golden_mqa_topk_cpu.py#L147) | `def main(argv=None):` | 定义 CPU 脚本入口，允许以传参形式复用。 |
| [148](../../tests/golden_mqa_topk_cpu.py#L148) | `args = arguments('cpu', argv)` | 解析 CPU 支持的参数。 |
| [149](../../tests/golden_mqa_topk_cpu.py#L149) | `case = make_case(args)` | 根据固定随机顺序创建打包输入和物理区间。 |
| [150](../../tests/golden_mqa_topk_cpu.py#L150) | `save(args, case, 'cpu', *cpu_golden(case))` | 调用独立计算与校验，再按用户指定路径保存参考值。 |
| [151](../../tests/golden_mqa_topk_cpu.py#L151) | `print(f'PASS cpu {args.s1}x{args.s2} block={args.size} width={args.width}')` | 只有所有检查通过才输出 PASS 和所测形状。 |
| [154](../../tests/golden_mqa_topk_cpu.py#L154) | `if __name__ == '__main__':` | 直接运行脚本时进入此分支。被 NPU 脚本导入时跳过。 |
| [155](../../tests/golden_mqa_topk_cpu.py#L155) | `main()` | 用当前命令行参数执行 CPU 验证。 |
