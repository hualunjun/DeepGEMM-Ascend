# IndexerPrologueQw

`deep_gemm.indexer_prologue_qw` prepares the packed query and the per-head weights used by a sparse attention indexer. The operator combines two projections. It applies interleaved RoPE and MXFP4 quantization to the MXFP8 projection and returns the scaled BF16 projection in FP32.

```python
wqb_nz = torch_npu.npu_format_cast(wqb, 29)
ww_nz = torch_npu.npu_format_cast(ww, 29)

q, descale_q, w = deep_gemm.indexer_prologue_qw(
    x, qr, wqb_nz, ww_nz, descale_qr, descale_wqb, rope_sin, rope_cos,
    softmax_scale=128 ** -0.5,
)
```

Convert the static weights to FRACTAL_NZ when loading the model. The table uses logical shapes. All tensors belong to the same NPU. `T` is the row count of `qr` and ranges from 1 through 262144.

| Input | Logical shape | Type and layout |
| --- | --- | --- |
| `x` | [at least T, 5120] | BF16, ND. Only the first T rows participate. |
| `qr` | [T, 1280] | E4M3FN or its uint8 byte representation, ND |
| `wqb` | [4096, 1280] | E4M3FN or its uint8 byte representation, FRACTAL_NZ |
| `ww` | [32, 5120] | BF16, FRACTAL_NZ |
| `descale_qr`, `descale_wqb` | [T, 20, 2], [4096, 20, 2] | Paired E8M0 bytes. Each byte scales 32 consecutive elements along K. |
| `rope_sin`, `rope_cos` | [T, 64] | FP32, ND. The two adjacent channels of a pair share an angle. |
| `softmax_scale` | Scalar | Multiplier for the W projection |

Optional keyword arguments `q`, `descale_q` and `w` supply individual output tensors. The function returns the supplied tensors in their respective positions.

| Output | Logical shape | Interpretation |
| --- | --- | --- |
| `q` | [T, 32, 64] | Packed uint8 E2M1. The even channel occupies the low nibble. |
| `descale_q` | [T, 32, 2, 2] | uint8 E8M0. Four scales per token and head, in channel order. |
| `w` | [T, 32] | FP32 |

## Numerical definition

1. Decode each MXFP8 operand by multiplying each group of 32 E4M3FN values by `2 ** (scale_byte - 127)`. Compute `qr @ wqb.T` with FP32 accumulation and reshape to [T, 32, 128].
2. Preserve channels 0 through 63. For channels 64 through 127, rotate adjacent values `(a, b)` into `(a * cos - b * sin, b * cos + a * sin)`.
3. For each group of 32 output channels, let `amax` be its largest absolute value. A nonzero group uses an E8M0 scale with biased exponent `max(1, 127 + ceil(log2(amax / 6)))`. An all-zero group uses byte 127. Divide by the decoded scale and round to the closest magnitude in `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, breaking midpoint ties in favor of the even code. Set the sign bit when the value is strictly negative.
4. Compute `w = (x[:T].float() @ ww.float().T) * softmax_scale`. Every output row corresponds to the same token in all three tensors.

## Kernel design

The binding launches one mixed Cube/Vector kernel on the current NPU stream. It chooses the Q schedule from the token count and available Cube cores.

| Workload | Q schedule | W schedule |
| --- | --- | --- |
| T ≤ 128 and at least 24 Cube cores | The first 16 cores each own two adjacent heads. On Ascend 950 each core computes them in sequence, handing the first head to the Vector subcores while the Cube starts the second. | The remaining cores concurrently process disjoint 16-token tiles. Each tile stages the full 5120-channel input and 32-column weight in L1. |
| T ≥ 256 | A task owns up to 128 tokens and 16 heads. On Ascend 950, when T is a multiple of 128 times the Cube core count, one task covers all 32 heads. Each task loads QR, its scales and its RoPE tables once. Vector writes each 16-head group independently. | On Ascend 950, when every core can own at least one full 128-row tile, W uses 128-row tiles, including a masked tail if needed. Smaller grids of tokens use 64-row tiles. |
| 129 ≤ T ≤ 255, or T ≤ 128 with fewer than 24 Cube cores | Each core processes assigned individual heads in 128-token tiles, keeping that head's weights resident across tiles. | W tiles contain 16 rows for T ≤ 128 and 64 rows otherwise. |

The grouped Q path stages the 1280-channel activation in L1. For T ≤ 128 on the Ascend 950 split Q/W schedule, it streams five 256-channel NZ weight windows with their MX scales for each head. Five K=256 Cube products produce one head, and FIX releases it into one of two 32 KiB score buffers per Vector subcore. The larger Q groups use two 640-channel windows and ten K=128 products for a pair of heads, with two 64 KiB score buffers per subcore. L0C retains FP32 partial sums across the K reduction. At most 32 live rows go to the first subcore alone. Larger tiles split the issued rows between the two subcores. Each Vector subcore signals release with its local slot ID. The Cube waits for both consumers before reusing the slot. Only live token rows reach the outputs.

Each Vector subcore quantizes the two heads separately. It rotates the trailing 64 FP32 channels by gathering each lane's adjacent partner. The quantizer keeps the high BF16 bits of each FP32 magnitude and folds discarded nonzero bits into a sticky low bit. This representation preserves midpoint equality for the subsequent hardware round-to-nearest-even E2M1 conversion. Adjacent-pair maxima followed by block reductions produce the four scale bytes. A separate sign mask handles the distinction between exact zero and negative values that round to zero. The kernel collects all packed head records for the group in UB, then issues one strided output transfer each for Q and its scales. The W epilogue multiplies the BF16 projection's FP32 accumulators by `softmax_scale` and stores FP32.

## Validation

Run `python -m pytest -q tests/test_indexer_prologue_qw.py` on the target NPU. The tests construct an independent CPU reference from the logical ND weights and compare all output elements. Inputs for the byte-exact cases have exactly representable dot products, which makes orientation, scale-pair ordering, tail handling and tie rounding testable without a floating-point tolerance on the packed output.

The minimum-normal regression uses a single nonzero FP8 input channel and two E8M0 scale bytes of 64. The resulting group mixes literal zero with values in units of 2⁻¹²⁶. It must emit scale byte 1 and packed bytes `02 0a 07 00` for the first eight channels.

## Performance measurement

To reproduce the DeepInfer measurements, pass the directory containing the two msprof workbooks, `kernel_details-DeepInfer-D.xlsx` (Decode) and `kernel_details-P-deepseek.xlsx` (Prefill). The report groups each device task's `Duration(us)` by phase, token count and W projection width. T=1 selects the compact W32 segment in the Prefill capture.

```sh
python tests/bench_indexer_prologue_qw.py --paths small \
    --deepinfer-profile-root /path/to/DeepInfer/data --t 96 4096 1 --out ipqw-model
```

`deepinfer-small-tasks.csv` records the source workbook and row, plus the shape evidence for T. `t_anchor_row` identifies the row with the shape, and `t_basis` indicates whether the shape was observed in this call or inferred from the preceding calls with matching projections. `deepinfer-small-medians.csv` reports the kernel name, sample count and median for each stage. Older exports under `prefill_csv/` and `decode_csv/` are also supported.

DeepInfer produces BF16 Q projection intermediates and BF16 index weights. Its joint Q-B projection also produces the main attention Q, so its full duration includes work outside the isolated indexer. See the [model measurements](仿真与优化.md).

Run the benchmark with an installed copy of the original CANNBot-DSL on the same NPU. Set `--dsl-path` to the reference checkout's `samples/attention` directory. The priority workloads are T=96 (decode) and T=4096 (prefill).

```sh
python tests/bench_indexer_prologue_qw.py \
    --paths dsl-small dsl native --dsl-path /path/to/cannbot-dsl/samples/attention \
    --t 96 4096 --repeats 15 --out ipqw-msprof
```

These three standalone paths receive the same reproducibly generated logical inputs. The `dsl-small` path uses vendor MXFP8 GEMM, interleaved rotation and dynamic MXFP4 quantization followed by a BF16-to-FP32 GEMM for W. It prepares a static ND copy of the W weights if the standalone GEMM needs that layout. The native and DSL kernels receive the original NZ weights. JIT compilation, static weight conversion, CPU verification and warmup precede the collection.

For each token count, the script requires byte-exact native Q, byte-exact scales on all paths and the DSL reference's FP32 W tolerances. The standalone and DSL Q comparisons permit the two numerically identical E2M1 zero encodings in individual nibbles and record the count.

The performance metric is the median per-call **Task Duration(us)** from CANN msprof `op_summary*.csv`. Each shape and implementation gets its own profile session, with 9–21 measured calls. Each DSL or native call contributes one mixed-kernel duration. A standalone sample sums every reported device task in one complete invocation. The collector checks that the ordered kernel types and task count repeat for every call. The output directory contains the raw profiles, per-call samples and medians in `durations.csv`, individual kernel samples in `kernel-durations.csv`, and the ratios of standalone and DSL median duration to native median duration in `speedups.csv`. The JSON includes the raw CSV paths.

The [initial device measurements](性能实测.md) and the [simulation-guided optimization report](仿真与优化.md) include the raw msprof task durations for each implementation.
