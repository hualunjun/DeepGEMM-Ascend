# Writeback-only revision: device validation

Source commits: qli-1226 c849ede, qli-1226-comment 5e8a0bf.
Both branches have identical modified production files.

The host Attention binding compiled successfully in a separate CPU-only container
using the existing test image. This does not establish device JIT compilation,
accuracy, performance, or full-package build success. source.sha256 has been
checked against the local source files, including unchanged unfused files.

Device jobs submitted on 209 on 2026-12-28 at approximately 11:18 CST:

- Card 3: launcher PID 1081023; /tmp/qli-writeback-card3-launcher.log;
  output /tmp/qli-grid.NWHqOnsH.
- Card 4: launcher PID 1081025; /tmp/qli-writeback-card4-launcher.log;
  output /tmp/qli-grid.gGSalzaU.
- Isolated kit: /tmp/q00957501-qli-writeback-1228-kit.

Each job waits for an idle, healthy card, then builds fresh bindings and a fresh
JIT cache. It runs the original row/MN Golden grid, global score and writeback
identity checks, boundary checks, candidate paired timings, and S1=4096 causal
and full-length comparisons with unfused MQA + DeepSelect. If another device
process appears it marks conflict and stops only its own container. Conflicted
timings must not be used. Containers and logs are retained.

Cards 3 and 4 completed all accuracy and performance tests without conflict.
Results are in card3/, card4/ and [REPORT.md](REPORT.md). Both source manifests
match this checkout. Each passed 360 relative-mode checks, 54 global checks,
eight boundary cases and the 131089 rejection check.
Card 4 first failed device enumeration before tests; retry output is
/tmp/qli-grid.qtyHnFQk, launcher /tmp/qli-writeback-card4-retry-launcher.log.
The user explicitly authorized terminating occupiers of cards 3/4 after the
initial wait. Two foreign processes on these cards were terminated through
their container PID namespace; no container or files were deleted.
Earlier global-path timings in ../209-s1-4k are historical and do not measure
this writeback-only revision.
