# NPU Golden 逐行说明

[回到校验指南](golden.md) · [NPU 源码](../../tests/golden_mqa_topk_npu.py) · [CPU 对照](golden_cpu.md)

NPU 版分为参考路径和待测路径。参考路径只调用未融合的 `fp8_fp4_mqa_logits`。普通 token 在设备上按分数阈值和物理列顺序选取。双输出 token 和块号沿用普通路径的前向同分规则。待测的 `fp8_fp4_mqa_logits_topk` 仅出现在 `fused_outputs` 里，保存时使用的是参考路径结果。

```bash
python3 tests/golden_mqa_topk_npu.py --s1 17 --s2 8192 --save npu.pt
python3 tests/golden_mqa_topk_npu.py --s1 17 --s2 8192 --reference-only --save ref.pt
```

### 为什么有两次比较

1. 首先用 CPU 反量化结果核对未融合 NPU 分数的相对平方误差。随后在完全相同的 BF16 有效前缀上用 CPU 排序，检查 NPU 参考选择是否正确。
2. 再将两次融合调用的三个输出逐元素对照 NPU 参考，绝对与相对容差均为零。这样能把分数计算的数值差异和排序、填充、索引错误区分开。

例如要从分数 [9,7,7,7,4] 中挑 3 个，门槛为 7。比门槛高的 9 占 1 个名额，3 个同分项只能再取 2 个。普通路径按列顺序计算同分前缀计数 [0,1,2,3,3]，选中列 0、1、2。实际宽度为 512，逻辑相同。双输出使用相同规则，候选块先对块内求最大值并强制保留末块。

## 逐行说明

点击行号可跳转到对应源码。

### 依赖和输入

| 行 | 源码 | 说明 |
|---:|---|---|
| [1](../../tests/golden_mqa_topk_npu.py#L1) | `"""Unfused NPU golden for local MXFP4 MQA Top512 and candidate blocks."""` | 标明参考使用未融合算子，范围为 MXFP4 稠密局部索引。 |
| [2](../../tests/golden_mqa_topk_npu.py#L2) | `import torch` | 导入 PyTorch，为设备计算提供张量和算子。 |
| [3](../../tests/golden_mqa_topk_npu.py#L3) | `import torch_npu  # noqa: F401` | 注册 Ascend 后端，使张量可以通过 .npu() 迁移。运行前需加载 CANN。 |
| [4](../../tests/golden_mqa_topk_npu.py#L4) | `import deep_gemm as dg` | 从当前构建中使用未融合 logits 和待测融合接口。 |
| [6](../../tests/golden_mqa_topk_npu.py#L6) | `import golden_mqa_topk_cpu as cpu` | 复用输入、常量和独立 CPU 校验，避免两个程序生成不同随机输入。 |
| [7](../../tests/golden_mqa_topk_npu.py#L7) | `from golden_mqa_topk_npu_basic import outputs` | 与 QBMM 入口共用按局部位置选择的函数。 |
| [10](../../tests/golden_mqa_topk_npu.py#L10) | `def device_inputs(case):` | 将同一份 CPU 输入字典转换为 DeepGEMM 需要的六个实参。 |
| [11](../../tests/golden_mqa_topk_npu.py#L11) | `def pack(name):` | 局部函数同时处理 Q 和 KV，不在这里重复量化。 |
| [12](../../tests/golden_mqa_topk_npu.py#L12) | `sf = case[name + '_sf'].reshape(-1, 2)` | 每 128 个逻辑通道有两个 int16 尺度字。Q 展平为 [S1×32,2]，K 为 [packed_K,2]。 |
| [13](../../tests/golden_mqa_topk_npu.py#L13) | `return case[name].npu(), sf.T.contiguous().npu().T` | 在 CPU 上转置并连续化，拷到 NPU 后再转回视图，最终形状不变且第 0 维步长为 1。这就是 MN-major 尺度布局。 |
| [15](../../tests/golden_mqa_topk_npu.py#L15) | `return (pack('q'), pack('kv'), case['weights'].npu(), case['starts'].npu(),` | 参数前四项依次为 Q 数据与尺度、K 数据与尺度、BF16 头权重、物理起点向量。 |
| [16](../../tests/golden_mqa_topk_npu.py#L16) | `case['ends'].npu(), case['max_seqlen_k'])` | 物理终点在设备上，最后的长度上限是主机整数。这个值不能取代每行的可见数。 |

### 按有效长度屏蔽并选取

| 行 | 源码 | 说明 |
|---:|---|---|
| [19](../../tests/golden_mqa_topk_npu.py#L19) | `def device_topk(logits, lengths, size, width):` | 在设备上把未融合 logits 转换为三份期望输出。 |
| [20](../../tests/golden_mqa_topk_npu.py#L20) | `"""Remove undefined suffixes before sharing the stable QBMM selector."""` | 选取前去掉每行未定义的后缀。 |
| [21](../../tests/golden_mqa_topk_npu.py#L21) | `cols = torch.arange(logits.size(1), dtype=torch.int32, device=logits.device)[None, :]` | 构造行内列号以标出可见区间。 |
| [22](../../tests/golden_mqa_topk_npu.py#L22) | `scores = logits.masked_fill(cols >= lengths.reshape(-1, 1), -torch.inf)` | 行尾无效分数置为负无穷，避免读到无效块内容。 |
| [23](../../tests/golden_mqa_topk_npu.py#L23) | `return outputs(scores, lengths, size, width)` | 按局部分数和行长计算 Top512 和候选块。 |

### 生成参考结果

| 行 | 源码 | 说明 |
|---:|---|---|
| [26](../../tests/golden_mqa_topk_npu.py#L26) | `def npu_golden(inputs, size, width):` | 公开的 NPU 入口接收设备参数元组、块长和输出宽度。 |
| [27](../../tests/golden_mqa_topk_npu.py#L27) | `"""No fused TopK calls. Bound temporary storage by processing at most 32 rows."""` | 只分批计算排序和归约，避免把多份全尺寸排名张量同时放在显存中。 |
| [28](../../tests/golden_mqa_topk_npu.py#L28) | `logits = dg.fp8_fp4_mqa_logits(*inputs)` | 调用未融合 MQA，得到 [S1,max_seqlen_k] 的 BF16 设备分数。完整分数矩阵仍需分配。 |
| [29](../../tests/golden_mqa_topk_npu.py#L29) | `lengths = inputs[4] - inputs[3]` | 物理终点减物理起点得到每行长度。直接传终点会导致非零偏移的行读得过长。 |
| [30](../../tests/golden_mqa_topk_npu.py#L30) | `chunks = []` | 记录各批三份索引，保留原始的查询顺序。 |
| [31](../../tests/golden_mqa_topk_npu.py#L31) | `for i in range(0, len(logits), 32):` | 按最多 32 行分批，末批可以不足 32 行。 |
| [32](../../tests/golden_mqa_topk_npu.py#L32) | `sl = slice(i, i + 32)` | 同一切片用于分数和长度，避免跨行错配。 |
| [33](../../tests/golden_mqa_topk_npu.py#L33) | `chunks.append(device_topk(logits[sl], lengths[sl], size, width))` | 每批均在 NPU 上独立计算普通和双输出参考。 |
| [34](../../tests/golden_mqa_topk_npu.py#L34) | `return logits, tuple(torch.cat(parts) for parts in zip(*chunks))` | 先按三种输出分组，再各自在第 0 维拼接。额外返回原始 logits 供 CPU 校验。 |

### 隔离待测实现和精确比对

| 行 | 源码 | 说明 |
|---:|---|---|
| [37](../../tests/golden_mqa_topk_npu.py#L37) | `def fused_outputs(inputs, size, width):` | 待测算子独立在此函数里执行，便于只生成参考结果时彻底跳过。 |
| [38](../../tests/golden_mqa_topk_npu.py#L38) | `"""Both operators under test, deliberately outside the reference calculation."""` | 两次调用共享输入，返回值的顺序和参考路径相同。 |
| [39](../../tests/golden_mqa_topk_npu.py#L39) | `blocks = torch.full((len(inputs[2]), width), -7, device=inputs[2].device, dtype=torch.int32)` | 提前为候选块分配连续 int32 缓冲。初值 −7 与合法块号、填充值 −1 均不同，能暴露遗漏写回。 |
| [40](../../tests/golden_mqa_topk_npu.py#L40) | `op = dg.fp8_fp4_mqa_logits_topk` | 绑定待测的融合函数，参考分数的生成不经过此处。 |
| [41](../../tests/golden_mqa_topk_npu.py#L41) | `plain = op(*inputs, cpu.TOPK, return_global_indices=False)` | 第一次只返回普通 token，显式选择局部索引。 |
| [42](../../tests/golden_mqa_topk_npu.py#L42) | `tokens = op(*inputs, cpu.TOPK, candidate_blocks=blocks, candidate_block_size=size,` | 第二次传入预分配的块缓冲和块长，获得候选源层的 token。 |
| [43](../../tests/golden_mqa_topk_npu.py#L43) | `return_global_indices=False)` | 双输出也保持局部索引，不能在设备端再叠加物理起点。 |
| [44](../../tests/golden_mqa_topk_npu.py#L44) | `return plain, tokens, blocks` | 返回普通 token、源层 token 和已原地写好的候选块。 |
| [47](../../tests/golden_mqa_topk_npu.py#L47) | `def compare(actual, expected, label):` | 接收待测结果、参考结果及当前校验阶段名称。 |
| [48](../../tests/golden_mqa_topk_npu.py#L48) | `for name, got, want in zip(('token_only', 'tokens', 'blocks'), actual, expected, strict=True):` | 严格按三个字段依次比较，输出个数不符时立即报错。 |
| [49](../../tests/golden_mqa_topk_npu.py#L49) | `torch.testing.assert_close(got.cpu(), want.cpu(), rtol=0, atol=0,` | 两边拷回 CPU 再逐元素比较，绝对误差和相对误差都为零，同时检查形状和 dtype。 |
| [50](../../tests/golden_mqa_topk_npu.py#L50) | `msg=lambda text: f'{label} {name}\n{text}')` | 出错时在 PyTorch 的诊断信息前标出失败阶段和具体字段。 |

### 分数误差与同分参考

| 行 | 源码 | 说明 |
|---:|---|---|
| [53](../../tests/golden_mqa_topk_npu.py#L53) | `def check_logits(case, logits):` | 输入为原始 CPU 字典和已经拷回 CPU 的未融合 logits。 |
| [54](../../tests/golden_mqa_topk_npu.py#L54) | `"""Compare valid scores and derive exact expected IDs from the same BF16 bits."""` | 对不同累加路径采用分数误差检查。在相同 BF16 数据上直接检查精确索引。 |
| [55](../../tests/golden_mqa_topk_npu.py#L55) | `error = norm = 0.` | 初始化平方误差分子及两组分数的能量和。 |
| [56](../../tests/golden_mqa_topk_npu.py#L56) | `rows = []` | 逐行收集 CPU 在设备分数上重建的三种索引。 |
| [57](../../tests/golden_mqa_topk_npu.py#L57) | `for i, scores in enumerate(cpu.score_rows(case)):` | 用 CPU 重新反量化并做 FP32 加权点积，逐行给出有效分数。 |
| [58](../../tests/golden_mqa_topk_npu.py#L58) | `row = logits[i, :scores.numel()]` | 只取设备上同长度的局部前缀。无效后缀不参与误差或排序。 |
| [59](../../tests/golden_mqa_topk_npu.py#L59) | `assert row.dtype == torch.bfloat16 and torch.isfinite(row).all()` | 要求未融合结果就是 BF16，所有可见分数都是有限数。 |
| [60](../../tests/golden_mqa_topk_npu.py#L60) | `error += (scores - row.float()).square().sum().item()` | 累加两侧分数逐元素之差的平方和。 |
| [61](../../tests/golden_mqa_topk_npu.py#L61) | `norm += (scores.square() + row.float().square()).sum().item()` | 将两侧分别平方求和后相加。先跨行累加再计算比值，长短行按有效元素贡献误差。 |
| [62](../../tests/golden_mqa_topk_npu.py#L62) | `rows.append(cpu.reference_row(row, case['width'], case['block_size']))` | 直接根据设备返回的 BF16 原始分数，用 CPU 稳定排序独立计算入选索引。 |
| [63](../../tests/golden_mqa_topk_npu.py#L63) | `diff = error / norm if norm else 0.` | 分子除以总能量。全空或两侧都全零时取 0，避免 0 除以 0。 |
| [64](../../tests/golden_mqa_topk_npu.py#L64) | `assert diff < 5e-4, diff` | 沿用原脚本要求，必须严格小于 5×10⁻⁴。此阈值仅用于分数，不放宽任何索引比较。 |
| [65](../../tests/golden_mqa_topk_npu.py#L65) | `return diff, tuple(torch.stack(col) for col in zip(*rows))` | 输出误差及三组 CPU 重建的索引张量。 |

### 命令行及兼容路径

| 行 | 源码 | 说明 |
|---:|---|---|
| [68](../../tests/golden_mqa_topk_npu.py#L68) | `def main(argv=None, *, cpu_select=False):` | argv 可由测试传入。cpu_select 仅供旧入口兼容，直接运行当前文件默认走 NPU 选择。 |
| [69](../../tests/golden_mqa_topk_npu.py#L69) | `args = cpu.arguments('npu', argv)` | 使用共享解析器，NPU 入口额外接受 --reference-only。 |
| [70](../../tests/golden_mqa_topk_npu.py#L70) | `case = cpu.make_case(args)` | 在 CPU 生成与独立 CPU 脚本相同的打包字节和可见区间。 |
| [71](../../tests/golden_mqa_topk_npu.py#L71) | `inputs = device_inputs(case)` | 按算子参数顺序迁移张量，构造两条路径共用的实参。 |
| [72](../../tests/golden_mqa_topk_npu.py#L72) | `if cpu_select:` | 旧入口以前在 CPU 选取索引，保留该调用方式。 |
| [73](../../tests/golden_mqa_topk_npu.py#L73) | `logits = dg.fp8_fp4_mqa_logits(*inputs)` | 兼容路径仍调用设备未融合 MQA 取得 BF16 分数。 |
| [74](../../tests/golden_mqa_topk_npu.py#L74) | `diff, expected = check_logits(case, logits.cpu())` | 兼容路径用 CPU 排序生成期望值，不导入 DeepSelect。 |
| [75](../../tests/golden_mqa_topk_npu.py#L75) | `else:` | 新的 NPU 入口默认执行此分支。 |
| [76](../../tests/golden_mqa_topk_npu.py#L76) | `logits, expected = npu_golden(inputs, args.size, args.width)` | 获得未融合原始 logits 和三份未融合设备参考。 |
| [77](../../tests/golden_mqa_topk_npu.py#L77) | `diff, independent = check_logits(case, logits.cpu())` | 在 CPU 核验分数误差，同时用同一份 BF16 分数重建期望索引。 |
| [78](../../tests/golden_mqa_topk_npu.py#L78) | `compare(expected, independent, 'unfused NPU vs CPU selection')` | 第一轮精确比对验证设备参考选择与 CPU 独立排序是否一致。 |
| [79](../../tests/golden_mqa_topk_npu.py#L79) | `if not args.reference_only:` | 若指定 --reference-only 则跳过这两次融合调用。 |
| [80](../../tests/golden_mqa_topk_npu.py#L80) | `actual = fused_outputs(inputs, args.size, args.width)` | 用同一份输入测试普通层和候选源层。 |
| [81](../../tests/golden_mqa_topk_npu.py#L81) | `compare(actual, expected, 'fused vs golden')` | 第二轮精确比对检查融合输出是否与独立参考一致。 |
| [82](../../tests/golden_mqa_topk_npu.py#L82) | `cpu.save(args, case, 'npu', *(x.cpu() for x in expected))` | 保存的是 expected 中的参考值，并统一转成 CPU 张量，文件可在无 NPU 环境中读取。 |
| [83](../../tests/golden_mqa_topk_npu.py#L83) | `print(f'PASS npu {args.s1}x{args.s2} block={args.size} width={args.width} diff={diff:.3g} '` | 打印查询形状、块长、输出宽度和分数误差。 |
| [84](../../tests/golden_mqa_topk_npu.py#L84) | `f'selector={"cpu" if cpu_select else "npu"} fused={not args.reference_only}')` | 记录实际使用的选择器以及是否调用了融合算子，便于识别只生成参考值的运行。 |
| [87](../../tests/golden_mqa_topk_npu.py#L87) | `if __name__ == '__main__':` | 仅在命令行直接运行时进入入口。 |
| [88](../../tests/golden_mqa_topk_npu.py#L88) | `main()` | 默认调用完整的 NPU 参考、独立 CPU 校验与融合输出比对。 |
