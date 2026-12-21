# Index_prolog scheduling on Ascend 950

Use one DeepGEMM JIT mixed kernel (one Cube and two Vector subcores per
block). The full prefill wave uses specialized Cube and Vector routines.
The standalone entry points keep their original tile selection. The host
selects a specialization from T, S, H and the actual runtime block count C.

## Decode

For T ≤ 128, H = 512, 1 ≤ S ≤ 256, C ≥ 24 and C > F = 16 + ceil(T/16),
blocks [0,16) own the 32 Q heads in pairs. Blocks [16,F) each produce a
16-row W tile. Remaining blocks run K with local rank block_idx − F and
width C − F. The K row count per tile is min(8, ceil(S/(2*(C−F)))).
Two tiles cover one wave of both Vector subcores where possible. The same
local rank and grid stride drive Cube, both Vector consumers and all ready
and release conditions. At T=S=96 and C=32 the division is 16/6/10 and
K uses five rows per tile. No block uses another block's UB or flags.

## Full prefill wave

For C ≥ 24, T = 128 C, H = 512 and 256 < S ≤ min(4096, 128 C), each
Cube owns 128 query rows. Its K tile has 64 rows when S ≤ 64 C and
128 otherwise. A block with no K rows still computes Q and W. When a
block has a K tile, FIX sends both halves to the Vector subcores with
flag 4, including a half that has no live rows.

On 3510, the Cube prefetches W while computing K. W starts with 512
columns for the 64-row K tile or 2048 columns for the 128-row tile.
After each of the first twelve Q pairs, it accumulates another 384
or 256 W columns respectively. Both paths cover 5120 columns in order.
W scores go to [232,240) KiB in each UB, with flag 5 after pair twelve.

Each of the first fourteen Q pairs shares one input and input-scale
load per K128 step. Two N128 MADs accumulate into distinct L0C regions.
Two FIX transfers fill adjacent halves of the same 256-column UB rows.
Only the second transfer publishes the pair. The last four heads are
published individually so that packing can start after the first head.
Both Vector subcores return the slot only after consuming both heads.

The score slots occupy [0,128) KiB. K uses upper UB storage. The first
packed Q band avoids the live K store sources. Later reuse waits for
the stores to drain. With a 128-row K tile, 64 rotary channels and up
to 6144 cache slots, the Vector path preloads Q angles and processes
the first Q pair between two groups of K stores. Larger caches and other
rotary sizes keep the general K handoff. No path changes the ordering
of contributions to an output or the duplicate-slot rule.

## Other shapes

The same launch executes Q/W, drains its handoffs, then runs K. The H=512,
S≤8192 path uses the standalone K tile sizing. Other K projections require
the original BF16 [S,128] temporary and a global Cube barrier. All C blocks
enter that path, even blocks without a Q/W tile. Zero K rows skip K.
The host forbids the cache sharing storage with other arguments.
Contiguous aligned inputs and default outputs require no staging kernels.

## Storage and instruction checks

* Q retains two 64 KiB score slots, two 16 KiB FP32 trig tables, up to
  64 KiB of packed heads and 4 KiB of scales per subcore, totaling
  228 KiB. The two short-head slots only need 32 KiB each.
* A K subcore owning R rows reserves one BF16 projection for the full
  prefill wave and two otherwise (256 or 512 bytes/row),
  gamma (256 bytes), FP32 angles (4 D bytes/row), packed data and scales
  (64 + 32 bytes/row), and padded positions and slots (up to 12 bytes/row
  rounded to eight rows). For R=64 and D=128 the full-wave suffix and
  seen arrays add (4096 + 8192) * 4 bytes and a collision slot adds 32.
  This uses 105,504 bytes, leaving 17,376 bytes before the 248 KiB working
  limit. The other K paths use the entire UB alone.
  Decode uses up to eight local matches and 256 suffix entries.
* The 64-row and 128-row prefill paths reach 501 and 511 KiB in L1.
  Q weights rotate over three or four slots. Coalescing weight-scale
  transfers reduces the number of scale loads per core from 82 to 16
  or 54. The two L0 operand banks have a physical stride of 32 KiB.
* FIX converts K to BF16. RMS reduction stays in registers and FP32 RoPE
  rounds to BF16 before K encoding. The Q vector functions process two
  heads of one row or two rows of one head, sharing scale reductions.
  Stores preserve packed byte layout and write only live rows.
* K writes packed bytes in input order within a subcore. For other tiles
  a suffix scan rejects earlier duplicate slots. The 8192-entry table is
  a filter, with exact comparison on collisions for larger caches.
