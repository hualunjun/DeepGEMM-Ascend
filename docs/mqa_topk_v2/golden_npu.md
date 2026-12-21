# NPU Golden 逐行说明

[回到校验指南](golden.md) · [NPU 源码](../../tests/golden_mqa_topk_npu.py) · [CPU 对照](golden_cpu.md)

NPU 版分为参考路径和待测路径。参考路径只调用未融合的 `fp8_fp4_mqa_logits`。普通 token 在设备上按分数阈值和物理列顺序选取。双输出 token 和块号各调用一次独立的 DeepSelect。待测的 `fp8_fp4_mqa_logits_topk` 仅出现在 `fused_outputs` 里，保存时使用的是参考路径结果。

```bash
python3 tests/golden_mqa_topk_npu.py --s1 17 --s2 8192 --save npu.pt
python3 tests/golden_mqa_topk_npu.py --s1 17 --s2 8192 --reference-only --save ref.pt
```

### 为什么有两次比较

1. 首先用 CPU 反量化结果核对未融合 NPU 分数的相对平方误差。随后在完全相同的 BF16 有效前缀上用 CPU 排序，检查 NPU 参考选择是否正确。
2. 再将两次融合调用的三个输出逐元素对照 NPU 参考，绝对与相对容差均为零。这样能把分数计算的数值差异和排序、填充、索引错误区分开。

例如要从分数 [9,7,7,7,4] 中挑 3 个，门槛为 7。比门槛高的 9 占 1 个名额，3 个同分项只能再取 2 个。普通路径按列顺序计算同分前缀计数 [0,1,2,3,3]，选中列 0、1、2。实际宽度为 512，逻辑相同。双输出的同分规则见 [CPU 页序说明](golden_cpu.md)。

## 逐行说明

点击行号可跳转到对应源码。表内保留每一行非空代码，空行只用于分隔函数或语句组。


### 依赖和输入

| 行 | 源码 | 说明 |
|---:|---|---|
| [1](../../tests/golden_mqa_topk_npu.py#L1) | `"""Unfused NPU golden for local MXFP4 MQA Top512 and candidate blocks."""` | 标明参考使用未融合算子，范围为 MXFP4 稠密局部索引。 |
| [2](../../tests/golden_mqa_topk_npu.py#L2) | `import torch` | 导入 PyTorch，为设备计算提供张量和算子。 |
| [3](../../tests/golden_mqa_topk_npu.py#L3) | `import torch_npu  # noqa: F401` | 注册 Ascend 后端，使张量可以通过 .npu() 迁移。运行前需加载 CANN。 |
| [4](../../tests/golden_mqa_topk_npu.py#L4) | `import deep_gemm as dg` | 从当前构建中使用未融合 logits 和待测融合接口。 |
| [6](../../tests/golden_mqa_topk_npu.py#L6) | `import golden_mqa_topk_cpu as cpu` | 复用输入、常量和独立 CPU 校验，避免两个程序生成不同随机输入。 |
| [9](../../tests/golden_mqa_topk_npu.py#L9) | `def device_inputs(case):` | 将同一份 CPU 输入字典转换为 DeepGEMM 需要的六个实参。 |
| [10](../../tests/golden_mqa_topk_npu.py#L10) | `def pack(name):` | 局部函数同时处理 Q 和 KV，不在这里重复量化。 |
| [11](../../tests/golden_mqa_topk_npu.py#L11) | `sf = case[name + '_sf'].reshape(-1, 2)` | 每 128 个逻辑通道有两个 int16 尺度字。Q 展平为 [S1×32,2]，K 为 [packed_K,2]。 |
| [12](../../tests/golden_mqa_topk_npu.py#L12) | `return case[name].npu(), sf.T.contiguous().npu().T` | 在 CPU 上转置并连续化，拷到 NPU 后再转回视图，最终形状不变且第 0 维步长为 1。这就是 MN-major 尺度布局。 |
| [14](../../tests/golden_mqa_topk_npu.py#L14) | `return (pack('q'), pack('kv'), case['weights'].npu(), case['starts'].npu(),` | 参数前四项依次为 Q 数据与尺度、K 数据与尺度、BF16 头权重、物理起点向量。 |
| [15](../../tests/golden_mqa_topk_npu.py#L15) | `case['ends'].npu(), case['max_seqlen_k'])` | 物理终点在设备上，最后的长度上限是主机整数。这个值不能取代每行的可见数。 |

### 普通 token 的并列处理

| 行 | 源码 | 说明 |
|---:|---|---|
| [18](../../tests/golden_mqa_topk_npu.py#L18) | `def plain_topk(row, valid, cols):` | row 是已对齐的二维 BF16 张量，valid 屏蔽无效列，cols 保存局部列号。 |
| [19](../../tests/golden_mqa_topk_npu.py#L19) | `"""Use the physical column order at the cutoff, including ties across pages."""` | 即使一个分数跨多个 2048 项页发生并列，也优先选择物理列号更小的项。 |
| [20](../../tests/golden_mqa_topk_npu.py#L20) | `raw = row.contiguous().view(torch.int16).int()` | 连续化后把 BF16 原始位解释为有符号 int16，扩为 int32 以防后续整数运算溢出。 |
| [21](../../tests/golden_mqa_topk_npu.py#L21) | `rank = torch.where(raw < 0, -32769 - raw, raw).float()` | 把负半轴次序翻转成单调递增的排名值。例如 −0 的原始值为 −32768，转换后为 −1，+0 为 0。转 FP32 后这些整数仍可精确表示。 |
| [22](../../tests/golden_mqa_topk_npu.py#L22) | `rank.masked_fill_(~valid, -65536.)` | 所有不可见项都放在最低合法排名之后，禁止无效位置参与门槛竞争。 |
| [23](../../tests/golden_mqa_topk_npu.py#L23) | `pivot = rank.topk(cpu.TOPK, dim=1).values[:, -1:]` | 每行只取 Top512 的第 512 大排名，保留单例维供广播。完全不依赖 topk 返回的并列下标。 |
| [24](../../tests/golden_mqa_topk_npu.py#L24) | `better, equal = rank > pivot, rank == pivot` | 分别标出必选项和需要裁决的同分项。 |
| [25](../../tests/golden_mqa_topk_npu.py#L25) | `quota = cpu.TOPK - better.float().sum(1, keepdim=True)` | 从 512 中扣除必选数，得到允许进入结果的同分项数量。 |
| [26](../../tests/golden_mqa_topk_npu.py#L26) | `keep = valid & (better \| (equal & (equal.float().cumsum(1) <= quota)))` | 沿列累加同分标志，保留最先达到配额的项。最后与 valid 相交，长度小于 512 时也不会选入填充列。 |
| [27](../../tests/golden_mqa_topk_npu.py#L27) | `sentinel = row.size(1)` | 对齐后的行宽比任意合法列号都大，可作为临时哨兵。 |
| [28](../../tests/golden_mqa_topk_npu.py#L28) | `positions = torch.where(keep, cols, sentinel).float()` | 将所有未选列替换为哨兵。双输出允许的最大长度为 524288，列号与哨兵都能用 FP32 精确表示。 |
| [29](../../tests/golden_mqa_topk_npu.py#L29) | `ids = positions.topk(cpu.TOPK, dim=1, largest=False).values.int()` | 选最小的 512 个列号并升序输出。若有效列不足 512，哨兵在尾部。 |
| [30](../../tests/golden_mqa_topk_npu.py#L30) | `return ids.masked_fill_(ids == sentinel, cpu.PAD)` | 在转回 int32 后写入 INT32_MAX，避免用 FP32 保存这个不能精确表示的最终填充值。 |

### 双输出使用未融合 DeepSelect

| 行 | 源码 | 说明 |
|---:|---|---|
| [33](../../tests/golden_mqa_topk_npu.py#L33) | `def select(scores, lengths, k, pad):` | 分数、每行有效数、选择宽度和填充值是两种选择共用的接口。 |
| [34](../../tests/golden_mqa_topk_npu.py#L34) | `"""Use the independent Ascend BF16 selector for both dual outputs."""` | token 和候选块分别调用相同的独立 BF16 选择器。 |
| [35](../../tests/golden_mqa_topk_npu.py#L35) | `import deep_select` | 延迟导入 DeepSelect，保留旧脚本无需安装它的 CPU 选择兼容路径。 |
| [37](../../tests/golden_mqa_topk_npu.py#L37) | `return deep_select.topk(scores, k, end=lengths, sorted=False, sorted_index=True,` | end 是从局部列 0 开始的有效数量。禁用分数排序、启用下标升序。并列成员由 DeepSelect 决定。 |
| [38](../../tests/golden_mqa_topk_npu.py#L38) | `indices_type=torch.int32, idx_oob_fill_value=pad, return_value=False)[1]` | 返回 int32 并按调用者要求填充，跳过分数输出，从返回二元组取索引。 |
| [41](../../tests/golden_mqa_topk_npu.py#L41) | `def device_topk(logits, lengths, size, width):` | 对一批 logits 构造三种设备参考值。size 是每块大小，width 是输出块数。 |
| [42](../../tests/golden_mqa_topk_npu.py#L42) | `"""Mask the invalid suffix before reducing blocks. Keep aligned DeepSelect rows."""` | 必须先屏蔽不可见后缀，再求块最大值，否则部分可见的末块会读入无效值。 |
| [43](../../tests/golden_mqa_topk_npu.py#L43) | `bound = logits.size(1)` | 记录未融合 logits 对外可见的列宽。行内某些位置可能没有写入。 |
| [44](../../tests/golden_mqa_topk_npu.py#L44) | `stride = (bound + 511) // 512 * 512` | 对齐到 512 个 BF16 元素即 1024 字节，同时保证每行至少有 512 列供选择。 |
| [45](../../tests/golden_mqa_topk_npu.py#L45) | `cols = torch.arange(stride, dtype=torch.int32, device=logits.device)[None, :]` | 构造单行 int32 列号，靠广播复用于所有行。 |
| [46](../../tests/golden_mqa_topk_npu.py#L46) | `valid = cols < lengths[:, None]` | 每行只允许从 0 到可见数减一的局部索引。 |
| [47](../../tests/golden_mqa_topk_npu.py#L47) | `row = torch.nn.functional.pad(logits, (0, stride - bound), value=-torch.inf)` | 将分数扩到对齐宽度，增加的列一律写负无穷。 |
| [48](../../tests/golden_mqa_topk_npu.py#L48) | `row = row.masked_fill(~valid, -torch.inf)` | 再次覆盖原有但不可见的列。只做右侧物理填充无法替代这个逐行掩码。 |
| [49](../../tests/golden_mqa_topk_npu.py#L49) | `plain = plain_topk(row, valid, cols)` | 用物理顺序算出普通层参考索引。 |
| [50](../../tests/golden_mqa_topk_npu.py#L50) | `tokens = select(row, lengths, cpu.TOPK, cpu.PAD)` | 在相同的有效分数上，用 DeepSelect 算出双输出 token，短行尾部补 INT32_MAX。 |
| [51](../../tests/golden_mqa_topk_npu.py#L51) | `count = (lengths + size - 1) // size` | 将有效 token 数向上除以块长。空行得到 0，残块按一块算。 |
| [52](../../tests/golden_mqa_topk_npu.py#L52) | `blocks = row.reshape(len(row), -1, size).amax(2).clamp_max(torch.finfo(row.dtype).max)` | 在每行按块取最大值，把普通块上限限制为 BF16 最大有限值。 |
| [53](../../tests/golden_mqa_topk_npu.py#L53) | `last = (count - 1).clamp_min(0).long()[:, None]` | 最后一个有效块的编号为 count−1。空行暂借第 0 列，避免向负下标写入。scatter 需要 long 索引。 |
| [54](../../tests/golden_mqa_topk_npu.py#L54) | `blocks.scatter_(1, last, torch.inf)` | 将末个非空块提权到正无穷，完整末块也适用。空行下一次选择的 end 为 0，临时写入不会被选中。 |
| [55](../../tests/golden_mqa_topk_npu.py#L55) | `blocks = torch.nn.functional.pad(blocks, (0, -blocks.size(1) % 512), value=-torch.inf)` | 将块分数也补齐至 512 项的倍数。补齐不改变 count。 |
| [56](../../tests/golden_mqa_topk_npu.py#L56) | `return plain, tokens, select(blocks, count, width, -1)` | 返回两种 token 和升序候选块号。块号仍从本行的起点计算，末尾填 −1。 |

### 生成参考结果

| 行 | 源码 | 说明 |
|---:|---|---|
| [59](../../tests/golden_mqa_topk_npu.py#L59) | `def npu_golden(inputs, size, width):` | 公开的 NPU 入口接收设备参数元组、块长和输出宽度。 |
| [60](../../tests/golden_mqa_topk_npu.py#L60) | `"""No fused TopK calls. Bound temporary storage by processing at most 32 rows."""` | 只分批计算排序和归约，避免把多份全尺寸排名张量同时放在显存中。 |
| [61](../../tests/golden_mqa_topk_npu.py#L61) | `logits = dg.fp8_fp4_mqa_logits(*inputs)` | 调用未融合 MQA，得到 [S1,max_seqlen_k] 的 BF16 设备分数。完整分数矩阵仍需分配。 |
| [62](../../tests/golden_mqa_topk_npu.py#L62) | `lengths = inputs[4] - inputs[3]` | 物理终点减物理起点得到每行长度。直接传终点会导致非零偏移的行读得过长。 |
| [63](../../tests/golden_mqa_topk_npu.py#L63) | `chunks = []` | 记录各批三份索引，保留原始的查询顺序。 |
| [64](../../tests/golden_mqa_topk_npu.py#L64) | `for i in range(0, len(logits), 32):` | 按最多 32 行分批，末批可以不足 32 行。 |
| [65](../../tests/golden_mqa_topk_npu.py#L65) | `sl = slice(i, i + 32)` | 同一切片用于分数和长度，避免跨行错配。 |
| [66](../../tests/golden_mqa_topk_npu.py#L66) | `chunks.append(device_topk(logits[sl], lengths[sl], size, width))` | 每批均在 NPU 上独立计算普通和双输出参考。 |
| [67](../../tests/golden_mqa_topk_npu.py#L67) | `return logits, tuple(torch.cat(parts) for parts in zip(*chunks))` | 先按三种输出分组，再各自在第 0 维拼接。额外返回原始 logits 供 CPU 校验。 |

### 隔离待测实现和精确比对

| 行 | 源码 | 说明 |
|---:|---|---|
| [70](../../tests/golden_mqa_topk_npu.py#L70) | `def fused_outputs(inputs, size, width):` | 待测算子独立在此函数里执行，便于只生成参考结果时彻底跳过。 |
| [71](../../tests/golden_mqa_topk_npu.py#L71) | `"""Both operators under test, deliberately outside the reference calculation."""` | 两次调用共享输入，返回值的顺序和参考路径相同。 |
| [72](../../tests/golden_mqa_topk_npu.py#L72) | `blocks = torch.full((len(inputs[2]), width), -7, device=inputs[2].device, dtype=torch.int32)` | 提前为候选块分配连续 int32 缓冲。初值 −7 与合法块号、填充值 −1 均不同，能暴露遗漏写回。 |
| [73](../../tests/golden_mqa_topk_npu.py#L73) | `op = dg.fp8_fp4_mqa_logits_topk` | 绑定待测的融合函数，参考分数的生成不经过此处。 |
| [74](../../tests/golden_mqa_topk_npu.py#L74) | `plain = op(*inputs, cpu.TOPK, return_global_indices=False)` | 第一次只返回普通 token，显式选择局部索引。 |
| [75](../../tests/golden_mqa_topk_npu.py#L75) | `tokens = op(*inputs, cpu.TOPK, candidate_blocks=blocks, candidate_block_size=size,` | 第二次传入预分配的块缓冲和块长，获得候选源层的 token。 |
| [76](../../tests/golden_mqa_topk_npu.py#L76) | `return_global_indices=False)` | 双输出也保持局部索引，不能在设备端再叠加物理起点。 |
| [77](../../tests/golden_mqa_topk_npu.py#L77) | `return plain, tokens, blocks` | 返回普通 token、源层 token 和已原地写好的候选块。 |
| [80](../../tests/golden_mqa_topk_npu.py#L80) | `def compare(actual, expected, label):` | 接收待测结果、参考结果及当前校验阶段名称。 |
| [81](../../tests/golden_mqa_topk_npu.py#L81) | `for name, got, want in zip(('token_only', 'tokens', 'blocks'), actual, expected, strict=True):` | 严格按三个字段依次比较，输出个数不符时立即报错。 |
| [82](../../tests/golden_mqa_topk_npu.py#L82) | `torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0,` | 两边拷回 CPU 再逐元素比较，绝对误差和相对误差都为零，同时检查形状和 dtype。 |
| [83](../../tests/golden_mqa_topk_npu.py#L83) | `msg=lambda text: f'{label} {name}\n{text}')` | 出错时在 PyTorch 的诊断信息前标出失败阶段和具体字段。 |

### 分数误差与同分参考

| 行 | 源码 | 说明 |
|---:|---|---|
| [86](../../tests/golden_mqa_topk_npu.py#L86) | `def check_logits(case, logits):` | 输入为原始 CPU 字典和已经拷回 CPU 的未融合 logits。 |
| [87](../../tests/golden_mqa_topk_npu.py#L87) | `"""Compare valid scores and derive exact expected IDs from the same BF16 bits."""` | 对不同累加路径采用分数误差检查。在相同 BF16 数据上直接检查精确索引。 |
| [88](../../tests/golden_mqa_topk_npu.py#L88) | `error = norm = 0.` | 初始化平方误差分子及两组分数的能量和。 |
| [89](../../tests/golden_mqa_topk_npu.py#L89) | `rows = []` | 逐行收集 CPU 在设备分数上重建的三种索引。 |
| [90](../../tests/golden_mqa_topk_npu.py#L90) | `for i, scores in enumerate(cpu.score_rows(case)):` | 用 CPU 重新反量化并做 FP32 加权点积，逐行给出有效分数。 |
| [91](../../tests/golden_mqa_topk_npu.py#L91) | `row = logits[i, :scores.numel()]` | 只取设备上同长度的局部前缀。无效后缀不参与误差或排序。 |
| [92](../../tests/golden_mqa_topk_npu.py#L92) | `assert row.dtype == torch.bfloat16 and torch.isfinite(row).all()` | 要求未融合结果就是 BF16，所有可见分数都是有限数。 |
| [93](../../tests/golden_mqa_topk_npu.py#L93) | `error += (scores - row.float()).square().sum().item()` | 累加两侧分数逐元素之差的平方和。 |
| [94](../../tests/golden_mqa_topk_npu.py#L94) | `norm += (scores.square() + row.float().square()).sum().item()` | 将两侧分别平方求和后相加。先跨行累加再计算比值，长短行按有效元素贡献误差。 |
| [95](../../tests/golden_mqa_topk_npu.py#L95) | `rows.append(cpu.reference_row(row, case['width'], case['block_size']))` | 直接根据设备返回的 BF16 原始分数，用 CPU 稳定排序独立计算入选索引。 |
| [96](../../tests/golden_mqa_topk_npu.py#L96) | `diff = error / norm if norm else 0.` | 分子除以总能量。全空或两侧都全零时取 0，避免 0 除以 0。 |
| [97](../../tests/golden_mqa_topk_npu.py#L97) | `assert diff < 5e-4, diff` | 沿用原脚本要求，必须严格小于 5×10⁻⁴。此阈值仅用于分数，不放宽任何索引比较。 |
| [98](../../tests/golden_mqa_topk_npu.py#L98) | `return diff, tuple(torch.stack(col) for col in zip(*rows))` | 输出误差及三组 CPU 重建的索引张量。 |

### 命令行及兼容路径

| 行 | 源码 | 说明 |
|---:|---|---|
| [101](../../tests/golden_mqa_topk_npu.py#L101) | `def main(argv=None, *, cpu_select=False):` | argv 可由测试传入。cpu_select 仅供旧入口兼容，直接运行当前文件默认走 NPU 选择。 |
| [102](../../tests/golden_mqa_topk_npu.py#L102) | `args = cpu.arguments('npu', argv)` | 使用共享解析器，NPU 入口额外接受 --reference-only。 |
| [103](../../tests/golden_mqa_topk_npu.py#L103) | `case = cpu.make_case(args)` | 在 CPU 生成与独立 CPU 脚本相同的打包字节和可见区间。 |
| [104](../../tests/golden_mqa_topk_npu.py#L104) | `inputs = device_inputs(case)` | 按算子参数顺序迁移张量，构造两条路径共用的实参。 |
| [105](../../tests/golden_mqa_topk_npu.py#L105) | `if cpu_select:` | 旧入口以前在 CPU 选取索引，保留该调用方式。 |
| [106](../../tests/golden_mqa_topk_npu.py#L106) | `logits = dg.fp8_fp4_mqa_logits(*inputs)` | 兼容路径仍调用设备未融合 MQA 取得 BF16 分数。 |
| [107](../../tests/golden_mqa_topk_npu.py#L107) | `diff, expected = check_logits(case, logits.cpu())` | 兼容路径用 CPU 排序生成期望值，不导入 DeepSelect。 |
| [108](../../tests/golden_mqa_topk_npu.py#L108) | `else:` | 新的 NPU 入口默认执行此分支。 |
| [109](../../tests/golden_mqa_topk_npu.py#L109) | `logits, expected = npu_golden(inputs, args.size, args.width)` | 获得未融合原始 logits 和三份未融合设备参考。 |
| [110](../../tests/golden_mqa_topk_npu.py#L110) | `diff, independent = check_logits(case, logits.cpu())` | 在 CPU 核验分数误差，同时用同一份 BF16 分数重建期望索引。 |
| [111](../../tests/golden_mqa_topk_npu.py#L111) | `compare(expected, independent, 'unfused NPU vs CPU selection')` | 第一轮精确比对验证设备参考选择与 CPU 独立排序是否一致。 |
| [112](../../tests/golden_mqa_topk_npu.py#L112) | `if not args.reference_only:` | 若指定 --reference-only 则跳过这两次融合调用。 |
| [113](../../tests/golden_mqa_topk_npu.py#L113) | `actual = fused_outputs(inputs, args.size, args.width)` | 用同一份输入测试普通层和候选源层。 |
| [114](../../tests/golden_mqa_topk_npu.py#L114) | `compare(actual, expected, 'fused vs golden')` | 第二轮精确比对检查融合输出是否与独立参考一致。 |
| [115](../../tests/golden_mqa_topk_npu.py#L115) | `cpu.save(args, case, 'npu', *(x.cpu() for x in expected))` | 保存的是 expected 中的参考值，并统一转成 CPU 张量，文件可在无 NPU 环境中读取。 |
| [116](../../tests/golden_mqa_topk_npu.py#L116) | `print(f'PASS npu {args.s1}x{args.s2} block={args.size} width={args.width} diff={diff:.3g} '` | 打印查询形状、块长、输出宽度和分数误差。 |
| [117](../../tests/golden_mqa_topk_npu.py#L117) | `f'selector={"cpu" if cpu_select else "npu"} fused={not args.reference_only}')` | 记录实际使用的选择器以及是否调用了融合算子，便于识别只生成参考值的运行。 |
| [120](../../tests/golden_mqa_topk_npu.py#L120) | `if __name__ == '__main__':` | 仅在命令行直接运行时进入入口。 |
| [121](../../tests/golden_mqa_topk_npu.py#L121) | `main()` | 默认调用完整的 NPU 参考、独立 CPU 校验与融合输出比对。 |
