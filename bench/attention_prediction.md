# Pre-registered prediction: K5 decode attention

Written 2026-12-24, after the K5 microbenchmark and GPU tests and before any end-to-end run with
K5. Stage 3 reports against this file.

**Inputs.**
- [`bench_profile_graph_20261224T060743Z.json`](results/bench_profile_graph_20261224T060743Z.json):
  the graphed decode step with K3. Attention takes 10.09 ms of a 30.7 ms step at B=128 (mean
  context 157 tokens) and 3.64 ms of 21.2 ms at B=32 (context 143).
- [`bench_microbench_20261224T064303Z.json`](results/bench_microbench_20261224T064303Z.json):
  K3 vs K5 per layer.
- [`bench_vllm_20261223T194204Z.json`](results/bench_vllm_20261223T194204Z.json): the last
  end-to-end round (packed prefill, K3). B=32: 73.6 s, 2,755 steps, 1,139.3 tok/s, vLLM shipped
  1,720.7. B=128: 35.4 s, 723 steps, 2,374.9 tok/s, vLLM 3,612.4.

**K5 attention per step.**
- At large sizes the microbenchmark puts K5 at about 1.2x the time to read the K/V once at the
  L4's 300 GB/s.
- Its small cases fit in the 48 MB L2, so they flatter every kernel.
- The floor at the profile's contexts is 1.92 ms per step at B=128 and 0.44 ms at B=32.

| B | K3 (measured) | K5 predicted | low | high | how the range is set |
|---|---|---|---|---|---|
| 128 | 10.09 ms | 2.3 ms | 1.9 | 2.9 | 1.0x to 1.5x the floor; the point is 1.2x |
| 32 | 3.64 ms | 1.0 ms | 0.53 | 2.7 | low 1.2x the floor; high K3 / 1.35, the microbenchmark's smallest-case speedup; point K3 / 3.7, its R=32 speedup at 512 tokens |

B=32 is the wide one. There are only 64 programs (32 rows x 2 KV heads) on 58 SMs, so latency per
program, not bandwidth, may set the time.

**End to end.** The rest of the step and the prefill are taken as unchanged. Saved time = steps x
attention saved per step.

| B | decode step | run | tok/s | change | vs vLLM shipped |
|---|---|---|---|---|---|
| 32 | 21.2 → 18.6 ms (18.1–20.3) | 73.6 → 66.3 s (65.0–71.0) | 1,264 (1,181–1,289) | +11% (+4 to +13%) | 73% (69–75%) |
| 128 | 30.7 → 22.9 ms (22.5–23.5) | 35.4 → 29.8 s (29.5–30.2) | 2,824 (2,783–2,852) | +19% (+17 to +20%) | 78% (77–79%) |

The tok/s change is measured against K3 as a separate variant in the same round, and the vLLM
ratio against vLLM rerun in that round. Absolute tok/s depends on the host: the Dec 23 host ran
about 4% slower than the one before.

**What would falsify it.**
- K5's attention in the profile falls outside the ranges above.
- The tok/s change falls outside its range.
- Greedy outputs diverge from K3 at anything but bf16 ties.
