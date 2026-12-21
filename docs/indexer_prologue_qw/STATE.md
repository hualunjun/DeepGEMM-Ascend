# IndexerPrologueQw development status

| Item | Evidence |
| --- | --- |
| Specification | The [operator definition and design](README.md) records the API, frozen geometry, finite-input MXFP4 numerical contract and tensor layouts from the CANNBot DSL sample. |
| Reference structure | DeepGEMM’s `mega_gate` supplies the binding, JIT and mixed Cube/Vector kernel pattern. |
| Target | Ascend 950, `dav-3510`. The two GEMMs, FP32 accumulation and group quantization place the operator in the complex review tier. |
| Review scope | `harness.review=auto`. The semantic review covers the token count from `qr`, extra `x` rows, paired scales along K, interleaved tail RoPE, signed nibbles, tie-to-even and the all-zero scale byte. Cube and Vector reviews cover tile bounds, UB layout and cross-pipeline ownership. |
| Correctness suite | [Pytest cases](../../tests/test_indexer_prologue_qw.py) cover decode, aligned and partial token blocks, raw FP8 storage, preallocated outputs and rejected inputs. |
| Selected kernel | On Ascend 950, each short Q core processes two heads in sequence using K=256 weight windows and sends the first head to the Vector subcores while starting the second. A full wave of 128-row Q tiles shares QR and RoPE across all 32 heads on each core. W uses 128-row tiles once every core can own a tile. The Vector epilogue retains its FP32-to-packed-MXFP4 rounding contract, and W retains FP32 scaling and output. |
| Device validation | The optimized implementation passed all 12 pytest cases on physical card 4. The upstream oracle passed at T=1, 96, 257, 4095, 4096, 4097 and 8192. All three outputs at T=262144 passed a repeated-row boundary check. |
| Performance acceptance | Relative to cannbot-dsl, msprof Task Duration(us) improved by 1.212× at T=96 and 1.111× at T=4096. Both fall short of the requested 1.5×. See the [optimized results and simulation traces](仿真与优化.md), [benchmark protocol](README.md#performance-measurement) and [initial measurements](性能实测.md). |
| Additional test harness | `harness.test_gate=off` in the parent project's AGENTS.md. |
