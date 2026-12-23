# 小算子 NPU Golden 逐行说明

[源码](../../tests/golden_mqa_topk_npu_basic.py) · [独立测试](../../tests/test_golden_mqa_topk_npu_basic.py) · [三种 Golden 的运行指南](golden.md) · [验证记录](golden_validation.md#小算子-npu-golden)

## 使用场景

这份参考实现从已打包的 Q、K 和尺度字节开始，使用 `torch_npu.npu_quant_matmul`（下文简称 QBMM）、ReLU、逐头乘加、索引和归约等基础操作，得到稠密 Prefill 的三个结果。生成阶段无需加载 DeepGEMM 或 DeepSelect。CPU 负责按原测试约定生成输入、检查区间、组织批次和保存文件。分数、掩码、并列裁决、块归约和选择均在 NPU 上完成。

在配置好 CANN、torch 和 torch_npu 的 Ascend 环境中，从仓库根目录运行。独立生成只需要 [CPU 脚本](../../tests/golden_mqa_topk_cpu.py) 与本脚本。对照模式还要能导入配套的 DeepGEMM。两种模式均不要求安装 DeepSelect。

```bash
# 只生成独立参考结果
python3 tests/golden_mqa_topk_npu_basic.py --reference-only --save basic.pt

# 对照未融合分数和两条融合路径，逐元素核对后保存参考值
python3 tests/golden_mqa_topk_npu_basic.py --s1 4096 --s2 131072 --save checked.pt

# 检查跨页同分、非零起点和不足一批的尾行
python3 tests/golden_mqa_topk_npu_basic.py --s1 35 --s2 131072 --ties
python3 tests/golden_mqa_topk_npu_basic.py --s1 521 --s2 512 --size 16 --width 16 --start 70003

# CPU 选择逻辑测试，以及需要设备和 DeepGEMM 的集成测试
python3 tests/test_golden_mqa_topk_npu_basic.py -v
MQA_BASIC_TEST_NPU=1 python3 tests/test_golden_mqa_topk_npu_basic.py -v
```

默认验证的两步彼此独立。第一步核对每个有效 BF16 分数的 16 位原始编码，第二步将普通输出和双输出分别与小算子参考值做零容差比较。保存的文件只含输入、配置与参考索引，不保存整张 logits。只生成时日志显示 `fused=False`，表示这次没有执行对照。

## 输入如何变成三份结果

设一批有 R 行查询，共享的 K 窗口有 L 行，单行上限为 S2。生成器固定 32 个 Q 头、1 个 K 头、D=128、Top512，默认块长 8、输出 2048 个候选块。起点、终点和输入布局见[张量契约](golden.md#算法和张量契约)。

| 阶段 | 形状或结果 | 关键约束 |
|---|---|---|
| QBMM | Q 字节 [R×32,64]，K 字节转置为 [64,L]，输出 BF16 [R×32,L] | 物理 64 字节代表 128 个 E2M1 数。Q 尺度 [R×32,2,2]，K 尺度转置到 [2,L,2] |
| ReLU 与加权 | [R,32,L] → [R,L] | 从 BF16 零开始，按头号 0～31 执行 addcmul，每个头累加后都保留 BF16 结果 |
| 区间与屏蔽 | [R,S2] | 从共享 K 窗口抽取每行的可见前缀。无效项写负无穷，屏蔽前先把无效的 gather 地址设为安全值 |
| 普通 token | token_only [R,512] | 并列按物理列优先，尾部填 INT32_MAX |
| 双输出 token | tokens [R,512] | 同分按较小列号优先，尾部填 INT32_MAX |
| 候选块 | blocks [R,width] | 对相邻位置取最大值，强制最后一个非空块入选。同分按块号从小到大选取，尾部填 −1 |

按本次 RightDownCausal 约定，除末行外可见数为 `max(0,S2−S1+i)`，末行可见 S2。若起点为 70003，局部列 0 对应物理 K 的 70003，块 0 也从这里开始。三种输出只写局部编号。

### 手算并列选择

对 [9,7,7,7,4] 取前 3 项。门槛为 7，严格胜出 1 项，还需取 2 个 7。等于门槛的标志为 [0,1,1,1,0]，前缀计数为 [0,1,2,3,3]，故选列 0、1、2。若最后一列为 10，则需先保留第 0、4 列，余下只取第 1 列。

旧脚本计算列优先级是为了重现 DeepSelect 跨页同分时选中的成员。当前只需按局部编号从小到大选择。第一次 TopK 只读分数门槛，第二次把已选中的下标按升序紧凑输出。无须计算页序或优先级门槛。

### 显存和精度

每次最多处理 32 行 Q，4K × 128K 的单批 QBMM 输出约为 256 MiB，完整 BF16 logits 约为 1 GiB。默认对照还会额外生成一份完整未融合分数。若多个请求的物理起点相隔很远，计算窗口覆盖最早起点至最晚终点，临时矩阵可能更大。该脚本为正确性参考，不能用来推算融合核耗时。

7 × 8192 的对照中，直接把所有头的 BF16 乘积求和有 36315 个分数值不同，逐头分开执行 BF16 乘法和加法有 31193 个不同。逐头使用 addcmul 和在 FP32 做单次乘加后逐头转 BF16 两种方式均为 0 个不同。这里选择 addcmul。实测与 [融合核的逐头乘加](../../deep_gemm/include/deep_gemm/mqa_logits.hpp#L98) 对齐。

## 逐行说明

点击行号可跳转到对应源码。

### 模块和输入格式

| 行 | 源码 | 说明 |
|---:|---|---|
| [1](../../tests/golden_mqa_topk_npu_basic.py#L1) | `"""Dense MXFP4 MQA golden using QBMM and basic NPU tensor operations."""` | 描述目标为单 K 头的稠密 MXFP4 打分及 TopK，参考计算由 QBMM 和基础操作组成。 |
| [2](../../tests/golden_mqa_topk_npu_basic.py#L2) | `import torch` | 引入张量、广播、逐项比较、规约和选择所需的 PyTorch API。 |
| [4](../../tests/golden_mqa_topk_npu_basic.py#L4) | `import golden_mqa_topk_cpu as cpu` | 与 CPU 版共享输入生成、接口常量及保存格式。这里没有调用 CPU 的打分或排序函数。 |
| [7](../../tests/golden_mqa_topk_npu_basic.py#L7) | `def mx_inputs(data, scales):` | 接收 CPU 上打包的数据及尺度。Q 和 K 可以共用同一个布局转换函数。 |
| [8](../../tests/golden_mqa_topk_npu_basic.py#L8) | `x = data.reshape(-1, 64).view(torch.uint8).npu()` | 每行保留 64 个字节，把 Q 行号与头号展平。view 只重解释原始字节，不能按数值做一次新的量化。 |
| [9](../../tests/golden_mqa_topk_npu_basic.py#L9) | `sf = scales.contiguous().view(torch.uint8).reshape(-1, 2, 2).npu()` | 尺度原为每行两个 int16。按连续字节查看后拆成两对 E8M0，得到 [行数,2,2]。 |
| [10](../../tests/golden_mqa_topk_npu_basic.py#L10) | `return x, sf` | 返回 NPU 上的字节张量。具体 FP4、E8M0 类型由 QBMM 参数指定。 |

### QBMM、ReLU 与逐头加权

| 行 | 源码 | 说明 |
|---:|---|---|
| [13](../../tests/golden_mqa_topk_npu_basic.py#L13) | `def qbmm_scores(q, sq, k, sk, weights):` | q 和 sq 属于当前查询批次，k 和 sk 对整批共享。weights 每行有 32 项。 |
| [14](../../tests/golden_mqa_topk_npu_basic.py#L14) | `"""One shared K matrix. Round each head's multiply-add once to BF16."""` | 说明每次更新一个头，乘加完成后保留 BF16，舍入点会影响后续并列关系。 |
| [15](../../tests/golden_mqa_topk_npu_basic.py#L15) | `import torch_npu` | 按需引入提供量化矩阵乘的 torch_npu。 |
| [17](../../tests/golden_mqa_topk_npu_basic.py#L17) | `dots = torch_npu.npu_quant_matmul(` | 调用 npu_quant_matmul 计算所有头在整个共享窗口上的点积。 |
| [18](../../tests/golden_mqa_topk_npu_basic.py#L18) | `q, k.T, sk.transpose(0, 1), pertoken_scale=sq,` | K 转置为 [64,L]。其尺度仅交换前两维，保持最后一维的两个指数顺序。Q 尺度按展平的行提供。 |
| [19](../../tests/golden_mqa_topk_npu_basic.py#L19) | `x1_dtype=torch_npu.float4_e2m1fn_x2, x2_dtype=torch_npu.float4_e2m1fn_x2,` | 两个输入都按每字节两个 E2M1 值解释，矩阵乘的逻辑归约维为 128。 |
| [20](../../tests/golden_mqa_topk_npu_basic.py#L20) | `scale_dtype=torch_npu.float8_e8m0fnu, pertoken_scale_dtype=torch_npu.float8_e8m0fnu,` | 左、右两侧的尺度以无符号 E8M0 格式解释，和数据的 FP4 编码独立。 |
| [21](../../tests/golden_mqa_topk_npu_basic.py#L21) | `group_sizes=[1, 1, 32], output_dtype=torch.bfloat16,` | 前两个分组维为 1，沿归约轴每 32 个数共享一个尺度。点积直接落成 BF16。 |
| [22](../../tests/golden_mqa_topk_npu_basic.py#L22) | `)` | 结束矩阵乘调用，dots 的两维为 R×32 和 L。 |
| [23](../../tests/golden_mqa_topk_npu_basic.py#L23) | `positive = dots.relu().reshape(len(weights), 32, -1)` | 先把负点积截为零，再恢复 [R,32,L]。不能先乘带负号的权重再做 ReLU。 |
| [24](../../tests/golden_mqa_topk_npu_basic.py#L24) | `scores = torch.zeros_like(positive[:, 0])` | 选第一个头作为形状和 dtype 模板，创建 [R,L] 的 BF16 零累加器。 |
| [25](../../tests/golden_mqa_topk_npu_basic.py#L25) | `for h in range(32):` | 按头号递增访问，和融合核矢量部分的循环顺序一致。 |
| [26](../../tests/golden_mqa_topk_npu_basic.py#L26) | `scores = torch.addcmul(scores, positive[:, h], weights[:, h, None])` | 本行第 h 个权重广播到所有 K 列。每轮用旧累加器加上激活与权重的乘积。 |
| [27](../../tests/golden_mqa_topk_npu_basic.py#L27) | `return scores` | 返回窗口坐标下的每行分数，还没有切到局部区间。 |

### 确定门槛并从左向右补足同分项

| 行 | 源码 | 说明 |
|---:|---|---|
| [30](../../tests/golden_mqa_topk_npu_basic.py#L30) | `def select(scores, lengths, k, pad):` | 选择前 k 个分数并按位置返回。 |
| [31](../../tests/golden_mqa_topk_npu_basic.py#L31) | `"""Take every strict winner, then fill the quota from left to right."""` | 先保留严格更优者，同分从左向右补足。 |
| [32](../../tests/golden_mqa_topk_npu_basic.py#L32) | `n = max(scores.size(1), k)` | 将列数补足到至少 k，兼容短行。 |
| [33](../../tests/golden_mqa_topk_npu_basic.py#L33) | `cols = torch.arange(n, dtype=torch.int32, device=scores.device)[None, :]` | 以物理列号定位成员和填充。 |
| [34](../../tests/golden_mqa_topk_npu_basic.py#L34) | `valid = cols < lengths.reshape(-1, 1)` | 每行使用自己的有效列数。 |
| [35](../../tests/golden_mqa_topk_npu_basic.py#L35) | `padded = torch.nn.functional.pad(scores, (0, n - scores.size(1)), value=-torch.inf)` | 列数不足 k 时在右侧补负无穷。 |
| [36](../../tests/golden_mqa_topk_npu_basic.py#L36) | `bits = padded.contiguous().view(torch.int16).int()` | 读取 BF16 位模式以处理符号位。 |
| [37](../../tests/golden_mqa_topk_npu_basic.py#L37) | `# Monotonic BF16 score, independent of the original column position.` | 键值只含分数信息，与列号无关。 |
| [38](../../tests/golden_mqa_topk_npu_basic.py#L38) | `rank = torch.where(bits < 0, -32769 - bits, bits).float()` | 把 BF16 位模式单调映射到可精确表示的 FP32 整数，保留正负零的编码顺序。 |
| [39](../../tests/golden_mqa_topk_npu_basic.py#L39) | `rank.masked_fill_(~valid, -65536.)` | 无效列放到所有有效分数之后。 |
| [40](../../tests/golden_mqa_topk_npu_basic.py#L40) | `pivot = rank.topk(k, dim=1).values[:, -1:]` | 取第 k 大分数作为门槛，忽略系统 TopK 返回的同分下标。 |
| [41](../../tests/golden_mqa_topk_npu_basic.py#L41) | `better, equal = rank > pivot, rank == pivot` | 分别标记严格高于门槛和等于门槛的成员。 |
| [42](../../tests/golden_mqa_topk_npu_basic.py#L42) | `quota = k - better.float().sum(1, keepdim=True)` | 可供临界并列项使用的名额等于 k 减去严格胜出数。 |
| [43](../../tests/golden_mqa_topk_npu_basic.py#L43) | `keep = valid & (better \| (equal & (equal.float().cumsum(1) <= quota)))` | 仅对同分标记计算前缀计数，选取前 quota 个，并去掉无效列。 |
| [44](../../tests/golden_mqa_topk_npu_basic.py#L44) | `# Compact in column order. Padding sorts after every valid position.` | 将选中的列依照原下标升序压紧。 |
| [45](../../tests/golden_mqa_topk_npu_basic.py#L45) | `positions = torch.where(keep, cols, n).float()` | 所有未选列使用哨兵 n，有效列号都小于 n。 |
| [46](../../tests/golden_mqa_topk_npu_basic.py#L46) | `ids = positions.topk(k, dim=1, largest=False).values.int()` | 取最小的 k 个列号，以升序输出。此处只整理已选成员。 |
| [47](../../tests/golden_mqa_topk_npu_basic.py#L47) | `return ids.masked_fill_(ids == n, pad)` | 不足 k 项时，按 token 或块的约定填充。 |

### 生成两种 token 与候选块

| 行 | 源码 | 说明 |
|---:|---|---|
| [50](../../tests/golden_mqa_topk_npu_basic.py#L50) | `def outputs(scores, lengths, size, width):` | 生成三份参考索引。 |
| [51](../../tests/golden_mqa_topk_npu_basic.py#L51) | `lengths = lengths.reshape(-1, 1)` | 统一为每行一个长度的二维张量。 |
| [52](../../tests/golden_mqa_topk_npu_basic.py#L52) | `tokens = select(scores, lengths, cpu.TOPK, cpu.PAD)` | 普通及双输出的 token 选择规则相同，只计算一次。 |
| [53](../../tests/golden_mqa_topk_npu_basic.py#L53) | `padded = torch.nn.functional.pad(scores, (0, -scores.size(1) % size), value=-torch.inf)` | 补齐到块长的倍数。负无穷对最大值归约没有贡献，全负行也适用。 |
| [54](../../tests/golden_mqa_topk_npu_basic.py#L54) | `maxima = padded.reshape(len(scores), -1, size).amax(2).clamp_max(torch.finfo(scores.dtype).max)` | 每 size 列取一次最大值，普通块限制在 BF16 最大有限值以内，为末块保留正无穷。 |
| [55](../../tests/golden_mqa_topk_npu_basic.py#L55) | `count = (lengths + size - 1) // size` | 用有效长度向上除以块大小得到块数，数量随行变化。 |
| [56](../../tests/golden_mqa_topk_npu_basic.py#L56) | `block_ids = torch.arange(maxima.size(1), dtype=torch.int32, device=scores.device)[None, :]` | 创建局部块号，块 0 永远从本行第一个有效 token 开始。 |
| [57](../../tests/golden_mqa_topk_npu_basic.py#L57) | `maxima = torch.where(block_ids == count - 1, torch.inf, maxima)` | 最后一个非空块提权到正无穷，整块也适用。空行的 count−1 为 −1，没有任何块被提权。 |
| [58](../../tests/golden_mqa_topk_npu_basic.py#L58) | `blocks = select(maxima, count, width, -1)` | 对块最大分数使用相同的从前向后选择规则。 |
| [59](../../tests/golden_mqa_topk_npu_basic.py#L59) | `return tokens.clone(), tokens, blocks` | 克隆 token 结果，让两套参考输出互不影响。 |

### 按批次执行并映射局部索引

| 行 | 源码 | 说明 |
|---:|---|---|
| [62](../../tests/golden_mqa_topk_npu_basic.py#L62) | `def npu_basic_golden(case):` | 公开入口接收 CPU 脚本 make_case 返回的字典，也可复用相同字段的已保存输入。 |
| [63](../../tests/golden_mqa_topk_npu_basic.py#L63) | `"""Only inputs and metadata originate on the host. All scoring and selection run on NPU."""` | 主机负责输入和元数据，批次内分数、有效性掩码及选择操作在设备上进行。 |
| [64](../../tests/golden_mqa_topk_npu_basic.py#L64) | `import torch_npu  # noqa: F401` | 注册 Ascend 后端。单独导入本模块做 CPU 选择单测时无需安装 torch_npu。 |
| [66](../../tests/golden_mqa_topk_npu_basic.py#L66) | `starts, ends = case['starts'], case['ends']` | 读出每行物理半开区间的起点与终点。 |
| [67](../../tests/golden_mqa_topk_npu_basic.py#L67) | `bound = case['max_seqlen_k']` | 读取单行长度上限，用于分配统一列宽。它可能小于物理 K 的总行数。 |
| [68](../../tests/golden_mqa_topk_npu_basic.py#L68) | `packed = len(case['kv'])` | packed 是打包后 K 张量的物理行数。 |
| [69](../../tests/golden_mqa_topk_npu_basic.py#L69) | `if not packed or (starts < 0).any() or (ends > packed).any() or (ends < starts).any() or (ends - starts > bound).any():` | 检查 K 非空，所有区间有序、物理地址合法且可见数不超过 bound。 |
| [70](../../tests/golden_mqa_topk_npu_basic.py#L70) | `raise ValueError('invalid packed KV range')` | 在任何设备寻址前拒绝错误区间。 |
| [71](../../tests/golden_mqa_topk_npu_basic.py#L71) | `base = min(int(starts.min()), packed - 1)` | 从最小起点开始截取共享 K 窗口。全空行起点恰好为 packed 时也保留最后一行供安全寻址。 |
| [72](../../tests/golden_mqa_topk_npu_basic.py#L72) | `stop = max(base + 1, int(ends.max()))` | 取最大排他终点，确保至少分配一个可读取的物理位置，空行不会保留该处的分数。 |
| [73](../../tests/golden_mqa_topk_npu_basic.py#L73) | `q, sq = mx_inputs(case['q'], case['q_sf'])` | 一次性将全部查询数据和尺度搬到 NPU。 |
| [74](../../tests/golden_mqa_topk_npu_basic.py#L74) | `k, sk = mx_inputs(case['kv'][base:stop], case['kv_sf'][base:stop])` | 用完全相同的物理切片准备 K 和 K 尺度，避免将起点以前无用的长前缀送入矩阵乘。 |
| [75](../../tests/golden_mqa_topk_npu_basic.py#L75) | `weights = case['weights'].npu()` | BF16 头权重保持 [S1,32]。 |
| [76](../../tests/golden_mqa_topk_npu_basic.py#L76) | `begin = starts.npu()[:, None]` | 每行起点扩成列向量，便于和整行列号相加。 |
| [77](../../tests/golden_mqa_topk_npu_basic.py#L77) | `lens = ends.npu()[:, None] - begin` | 在 NPU 端对每行求有效数，后面全部选择都使用这个局部长度。 |
| [78](../../tests/golden_mqa_topk_npu_basic.py#L78) | `cols = torch.arange(bound, dtype=torch.int32, device=q.device)[None, :]` | 枚举统一列宽中的局部列号，不包含物理起点。 |
| [79](../../tests/golden_mqa_topk_npu_basic.py#L79) | `logits = torch.empty((len(weights), bound), dtype=torch.bfloat16, device=q.device)` | 分配 [S1,bound] 的 BF16 分数矩阵，交给后面的独立核对步骤。 |
| [80](../../tests/golden_mqa_topk_npu_basic.py#L80) | `chunks = []` | 按顺序保存三类结果的小批次张量。 |
| [81](../../tests/golden_mqa_topk_npu_basic.py#L81) | `for i in range(0, len(weights), 32):` | 最多同时计算 32 行 Q，限制临时点积与排序矩阵的大小。 |
| [82](../../tests/golden_mqa_topk_npu_basic.py#L82) | `sl = slice(i, i + 32)` | 切片同时用于权重、区间和输出，末批会按实际剩余行数截断。 |
| [83](../../tests/golden_mqa_topk_npu_basic.py#L83) | `heads = slice(i * 32, (i + 32) * 32)` | 一个查询对应 32 个头。将行号转换为展平后的 Q 和 Q 尺度行范围。 |
| [84](../../tests/golden_mqa_topk_npu_basic.py#L84) | `# Packed FP4 QBMM needs a zero-offset Q buffer on CANN 9.2.1.` | 记录实测的打包 FP4 存储偏移问题，具体复现结果见验证记录。 |
| [85](../../tests/golden_mqa_topk_npu_basic.py#L85) | `raw = qbmm_scores(q[heads].clone(), sq[heads], k, sk, weights[sl])` | clone 为当前 Q 切片分配起点为零的独立缓冲，尺度切片可直接使用。所有批次共享 K。 |
| [86](../../tests/golden_mqa_topk_npu_basic.py#L86) | `physical = begin[sl] - base + cols` | 起点减去窗口基址，再加局部列号，得到从当前矩阵乘结果读取的物理列。 |
| [87](../../tests/golden_mqa_topk_npu_basic.py#L87) | `indices = torch.where(cols < lens[sl], physical, 0).long()` | 对不可见列先给出安全下标 0。转换为 long 以供 gather 使用。 |
| [88](../../tests/golden_mqa_topk_npu_basic.py#L88) | `scores = raw.gather(1, indices).masked_fill_(cols >= lens[sl], -torch.inf)` | 每行取回自己的可见前缀，将安全占位和所有无效项覆盖为负无穷。 |
| [89](../../tests/golden_mqa_topk_npu_basic.py#L89) | `logits[sl] = scores` | 将结果写入完整 logits 的对应查询行，供返回或交叉核验。 |
| [90](../../tests/golden_mqa_topk_npu_basic.py#L90) | `chunks.append(outputs(scores, lens[sl], case['block_size'], case['width']))` | 计算本批的三个索引张量，保持输入行的顺序。 |
| [91](../../tests/golden_mqa_topk_npu_basic.py#L91) | `return logits, tuple(torch.cat(parts) for parts in zip(*chunks))` | 同类输出按查询维拼接，与 BF16 参考分数一起返回。 |

### 独立验证与命令行

| 行 | 源码 | 说明 |
|---:|---|---|
| [94](../../tests/golden_mqa_topk_npu_basic.py#L94) | `def verify(case, logits, expected):` | 这里开始进入待测实现的比对阶段，参考输出此前已经生成。 |
| [95](../../tests/golden_mqa_topk_npu_basic.py#L95) | `"""Import the operators under test only after computing the independent golden."""` | 强调待测实现仅用于核验，不能把它的结果作为小算子输入。 |
| [96](../../tests/golden_mqa_topk_npu_basic.py#L96) | `import golden_mqa_topk_npu as baseline` | 延迟导入旧脚本的调用封装。只生成参考时不会加载该脚本或 DeepGEMM。 |
| [98](../../tests/golden_mqa_topk_npu_basic.py#L98) | `inputs = baseline.device_inputs(case)` | 复用旧版输入布局转换，提供相同的打包字节、权重和物理起止位置。 |
| [99](../../tests/golden_mqa_topk_npu_basic.py#L99) | `reference = baseline.dg.fp8_fp4_mqa_logits(*inputs)` | 调用未融合 MQA 生成待比对的设备分数。这里没有调用旧版选择器。 |
| [100](../../tests/golden_mqa_topk_npu_basic.py#L100) | `cols = torch.arange(logits.size(1), device=logits.device, dtype=torch.int32)[None, :]` | 按参考矩阵的宽度生成一行列号。 |
| [101](../../tests/golden_mqa_topk_npu_basic.py#L101) | `lengths = (inputs[4] - inputs[3])[:, None]` | 从提供给旧接口的物理终点与起点计算每行有效数。 |
| [102](../../tests/golden_mqa_topk_npu_basic.py#L102) | `for i in range(0, len(logits), 32):` | 同样分批比较，减少比较操作的峰值临时空间。 |
| [103](../../tests/golden_mqa_topk_npu_basic.py#L103) | `sl = slice(i, i + 32)` | 对照矩阵与参考矩阵使用相同的查询行范围。 |
| [104](../../tests/golden_mqa_topk_npu_basic.py#L104) | `target = reference[sl].masked_fill(cols >= lengths[sl], -torch.inf)` | 把未融合实现无须写入的无效区域统一为负无穷，避免比较未定义内容。 |
| [105](../../tests/golden_mqa_topk_npu_basic.py#L105) | `torch.testing.assert_close(logits[sl].view(torch.int16), target.view(torch.int16), rtol=0, atol=0)` | 按 int16 比较原始编码，两侧的有效 BF16 分数必须逐位一致，包含零的符号位。 |
| [106](../../tests/golden_mqa_topk_npu_basic.py#L106) | `actual = baseline.fused_outputs(inputs, case['block_size'], case['width'])` | 调用两次融合算子得到普通 token、双输出 token、候选块三个待测结果。 |
| [107](../../tests/golden_mqa_topk_npu_basic.py#L107) | `baseline.compare(actual, expected, 'fused vs basic NPU')` | 三份结果分别核对形状、类型和下标，全部零容差。 |
| [110](../../tests/golden_mqa_topk_npu_basic.py#L110) | `def main(argv=None):` | 入口可在命令行使用，也允许单测显式传入参数列表。 |
| [111](../../tests/golden_mqa_topk_npu_basic.py#L111) | `args = cpu.arguments('npu', argv)` | 沿用已有 NPU 脚本的参数解析，保留 --reference-only 和 --save。 |
| [112](../../tests/golden_mqa_topk_npu_basic.py#L112) | `case = cpu.make_case(args)` | 固定随机种子和抽样顺序，按相同右下因果端点构造输入。 |
| [113](../../tests/golden_mqa_topk_npu_basic.py#L113) | `logits, expected = npu_basic_golden(case)` | 先生成分数和三个参考结果，整个计算不调用融合接口。 |
| [114](../../tests/golden_mqa_topk_npu_basic.py#L114) | `if not args.reference_only:` | 只有请求对照时才进入验证函数。只生成参考无需安装 DeepGEMM。 |
| [115](../../tests/golden_mqa_topk_npu_basic.py#L115) | `verify(case, logits, expected)` | 对比未融合分数和两个融合接口，任何差异都会使脚本失败。 |
| [116](../../tests/golden_mqa_topk_npu_basic.py#L116) | `cpu.save(args, case, 'npu_basic', *(x.cpu() for x in expected))` | 将参考索引搬回 CPU，保存来源字段 npu_basic 及原始输入。没有指定路径时不写文件。 |
| [117](../../tests/golden_mqa_topk_npu_basic.py#L117) | `print(f'PASS npu_basic {args.s1}x{args.s2} block={args.size} width={args.width} '` | 输出形状和候选块参数，便于定位运行配置。 |
| [118](../../tests/golden_mqa_topk_npu_basic.py#L118) | `f'fused={not args.reference_only}')` | 标明此次是否执行过融合对照，防止把仅生成参考误读成融合通过。 |
| [121](../../tests/golden_mqa_topk_npu_basic.py#L121) | `if __name__ == '__main__':` | 直接运行脚本时调用入口。作为模块导入时跳过。 |
| [122](../../tests/golden_mqa_topk_npu_basic.py#L122) | `main()` | 按命令行参数执行完整流程。 |
