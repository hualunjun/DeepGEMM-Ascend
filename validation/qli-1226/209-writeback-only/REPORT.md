# Original MQA TopK with writeback-only index postprocessing

2026-12-28. Source: qli-1226 c849ede / qli-1226-comment 5e8a0bf.

Only output packing/writeback adds the row start and changes INT_MAX padding to -1. Token-only calls retain the original dense kernel. Candidate calls retain their original kernel and unchanged candidate blocks. Score calculation, selection and tie handling remain unchanged. Unfused API/JIT/device files are unchanged. Historical DeepSelect-aligned global timings do not describe this revision.

## Accuracy and methodology

Card 3 completed without conflict: row/MN Golden grids each 90 cases, checking two output modes (360 relative-mode checks); 54 global-mode checks including layouts, long/short/empty rows, starts above 64K, flat ties, blocks 8/16, and Q135/268/269; eight boundary cases plus rejection of 131089. DeepSelect comparison requires exact Top512 BF16 score multisets, not tied indices. New output additionally equals original fused output after offset/padding conversion; candidate blocks are identical.

FP4 H32 D128 Top512, S1=4096, row scales, start=70003. Three warmups, seven rotated/reversed rounds of ten calls, median NPU-event whole-chain time. Inputs and initial JIT excluded. Unfused DeepSelect directly emits global/-1 indices. Benchmarks also assert full-row writeback equivalence, bounds/order, and sampled exact BF16 Top512 scores (17 rows). Causal inputs are synthetic, not a model replay.

## Card 3: causal, milliseconds

| S2 | Unfused | Raw relative fused | Relative + postprocess | Writeback-only | Saving vs unfused | Saving vs postprocess (us) |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 0.6073 | 0.3488 | 0.3707 | 0.3512 | 42.16% | 19.51 |
| 16384 | 0.9571 | 0.7090 | 0.7300 | 0.7095 | 25.88% | 20.53 |
| 32768 | 1.6695 | 1.4114 | 1.4328 | 1.4142 | 15.29% | 18.57 |
| 65536 | 3.0552 | 2.8058 | 2.8267 | 2.8067 | 8.13% | 20.01 |
| 65544 | 3.0599 | 2.8085 | 2.8301 | 2.8093 | 8.19% | 20.82 |
| 131072 | 5.8266 | 5.5804 | 5.6020 | 5.5821 | 4.20% | 19.93 |
| 131088 | 5.8321 | 5.5869 | 5.6081 | 5.5877 | 4.19% | 20.36 |

## Card 3: full, milliseconds

| S2 | Unfused | Raw relative fused | Relative + postprocess | Writeback-only | Saving vs unfused | Saving vs postprocess (us) |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 0.6924 | 0.4461 | 0.4677 | 0.4486 | 35.20% | 19.07 |
| 16384 | 1.0405 | 0.7967 | 0.8174 | 0.7975 | 23.36% | 19.87 |
| 32768 | 1.7522 | 1.4972 | 1.5184 | 1.4976 | 14.53% | 20.82 |
| 65536 | 3.1360 | 2.8900 | 2.9117 | 2.8913 | 7.80% | 20.44 |
| 65544 | 3.1356 | 2.8905 | 2.9124 | 2.8916 | 7.78% | 20.82 |
| 131072 | 5.9109 | 5.6654 | 5.6863 | 5.6659 | 4.15% | 20.42 |
| 131088 | 5.9074 | 5.6667 | 5.6879 | 5.6680 | 4.05% | 19.83 |

## Candidate source layer, card 3

| Q | Bound | Block | Relative + postprocess (us) | Writeback-only (us) | Saving (us) |
|---:|---:|---:|---:|---:|---:|
| 135 | 131088 | 8 | 296.744 | 289.302 | 7.443 |
| 269 | 131088 | 8 | 484.495 | 477.035 | 7.460 |

## Model implication

At S2=65544: causal writeback-only is 2.8093 ms, saving 20.82 us against relative+postprocess and 8.19% against unfused; full is 2.8916 ms, saving 20.82 us and 7.78%. The median difference from raw relative fusion is only 0.74/1.07 us. These differences are not isolated measurements of index instructions. The previous global-path dispatch regression does not apply.

If model layers 2/8/14 each match this dense shape, their aggregate saving would be about 62 us; layer 20 candidate measurements save about 7.4 us, giving roughly 70 us/step. This is an illustrative sum of microbenchmarks, not measured model speedup. Graph mode, packed requests, actual lengths and concurrency matter. Check mqa_topk_global_indices_preserves_selection, enable return_global_indices and bypass the three postprocessing calls. Keep candidate blocks and Decode/sparse index restoration unchanged. No end-to-end TTFT or throughput improvement percentage is claimed.

Card 4 first attempt failed device enumeration (zero visible devices) before numeric tests. Its retry completed all tests without conflict, with the same pass counts as card 3. Both source manifests match the local checkout.


## Card 4: causal, milliseconds

| S2 | Unfused | Raw relative fused | Relative + postprocess | Writeback-only | Saving vs unfused | Saving vs postprocess (us) |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 0.6073 | 0.3485 | 0.3697 | 0.3511 | 42.18% | 18.55 |
| 16384 | 0.9574 | 0.7082 | 0.7297 | 0.7090 | 25.95% | 20.69 |
| 32768 | 1.6692 | 1.4110 | 1.4322 | 1.4118 | 15.42% | 20.47 |
| 65536 | 3.0543 | 2.8049 | 2.8262 | 2.8050 | 8.16% | 21.16 |
| 65544 | 3.0587 | 2.8075 | 2.8287 | 2.8084 | 8.18% | 20.23 |
| 131072 | 5.8253 | 5.5780 | 5.5996 | 5.5788 | 4.23% | 20.75 |
| 131088 | 5.8305 | 5.5850 | 5.6060 | 5.5855 | 4.20% | 20.56 |


## Card 4: full, milliseconds

| S2 | Unfused | Raw relative fused | Relative + postprocess | Writeback-only | Saving vs unfused | Saving vs postprocess (us) |
|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 0.6926 | 0.4460 | 0.4675 | 0.4479 | 35.33% | 19.55 |
| 16384 | 1.0406 | 0.7968 | 0.8179 | 0.7974 | 23.37% | 20.51 |
| 32768 | 1.7527 | 1.4969 | 1.5189 | 1.4986 | 14.50% | 20.32 |
| 65536 | 3.1365 | 2.8906 | 2.9120 | 2.8909 | 7.83% | 21.15 |
| 65544 | 3.1363 | 2.8922 | 2.9138 | 2.8931 | 7.76% | 20.67 |
| 131072 | 5.9115 | 5.6648 | 5.6855 | 5.6653 | 4.16% | 20.19 |
| 131088 | 5.9072 | 5.6662 | 5.6871 | 5.6672 | 4.06% | 19.87 |
