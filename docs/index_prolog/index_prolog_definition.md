# Index_prolog

`deep_gemm.index_prolog` combines the existing `indexer_prologue_qw` and
`index_prolog_k` contracts. `deep_gemm.Index_prolog` is an alias.
All inputs are on the same NPU. Q/W and K may have different row counts
because a compressor can produce fewer keys than queries.

```python
q, descale_q, w, cache = deep_gemm.index_prolog(
    x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
    latent, wk, norm_weight, positions, cos_sin_cache, slots, index_k_cache,
    softmax_scale=128 ** -0.5, eps=1e-6, is_neox=False,
)
```

* Q/W uses [the original shapes and formats](../indexer_prologue_qw/README.md).
  T = qr.size(0) is in [1, 262144]. Only x[:T] participates. Optional keyword
  destinations q, descale_q and w retain their identity, including strided views.
  Returned shapes are [T,32,64] uint8, [T,32,2,2] uint8 and [T,32] FP32.
* K uses BF16 latent[S,H], wk[128,H] (ND or FRACTAL_NZ) and contiguous
  norm_weight[128]. S is in [0, INT32_MAX]. H is a positive multiple of 16
  up to INT32_MAX. The inner stride of latent and ND wk is 1. NZ wk has
  contiguous storage [H/16,8,16,16] with zero offset.
  Contiguous positions[S] is int32 or int64. cos_sin_cache[P,D] is FP32
  with unit last stride and D = 64 or 128. Each row holds D/2 cosines then
  D/2 sines. Contiguous slots[S] is int32. Positions of valid slots must
  index the table. Participating rows must have finite values with representable
  intermediate results, finite FP32 softmax_scale and positive finite FP32 eps.
  No special NaN or infinity propagation through FP4 is defined.
* The fourth output is the input uint8 index_k_cache[pages,B,1,68] updated
  in place. 1 ≤ B ≤ INT32_MAX. Nonempty K requires at least one page.
  The last stride is one, the slot stride is 68 for B > 1 and the page
  stride is at least 68 B for multiple pages. Each page stores
  B contiguous 64-byte keys, then B contiguous four-byte scale vectors.
  Invalid slots (negative or >= pages * B) are skipped before reading the
  RoPE table. For repeats the final input row wins. S = 0 leaves cache
  untouched. The cache must have separate storage from all other arguments.
  Supplied Q/W destinations must be mutually disjoint.

## Numerical reference

```python
# decode multiplies E4M3FN by 2**(scale_byte - 127) per 32 K channels.
a = decode(qr, descale_qr) @ decode(wqb, descale_wqb).T
a = a.reshape(T, 32, 128)
a[..., 64:] = interleaved_rope(a[..., 64:], rope_cos[:, None, :], rope_sin[:, None, :])
q, descale_q = pack_q(a)
w = (x[:T].float() @ ww.float().T) * softmax_scale
p = (latent.float() @ wk.float().T).bfloat16().float()
rstd = (p.square().mean(-1, keepdim=True) + eps).rsqrt()
z = (p * rstd * norm_weight.float()).bfloat16()
for i, dest in enumerate(slots):
    if 0 <= dest < pages * B:
        v = z[i].float()
        v[-D:] = rotate(v[-D:], cos_sin_cache[positions[i]], is_neox)
        write_key_and_scales(index_k_cache, dest, pack_k(v.bfloat16()))
```

Rotate adjacent pairs (or pair the two halves for K with is_neox) by
(a cos − b sin, b cos + a sin). Keep the FP32 Cube reduction order of each
original projection and the original K RMS reduction and split epsilon.
Compensated reciprocal square root and fused multiply-add can differ from
CPU math in the last bits. BF16 roundings matter at FP4 midpoints. Each group of 32 uses
a UE8M0 scale with byte max(1, 127 + ceil(log2(amax / 6))) for nonzero
amax. The all-zero byte is 127 for Q and 1 for K. Divide by the decoded
scale, round to E2M1 nearest even, and put the earlier channel in the low
nibble. Q retains the sign of a negative nonzero value rounded to zero.
K uses the original BF16 converter. Random data near rounding boundaries
is compared against both standalone kernels. Independent CPU oracles use
exactly representable dot products to isolate layout and rounding errors.
