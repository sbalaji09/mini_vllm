# Pre-registered prediction: fused q/k/v and gate/up GEMMs

Written 2026-12-27, before any fused-GEMM code exists. Stage 3 reports against this file.
(Corrected 2026-12-27, after the measuring round; no number below changed. The eager and graphed
GEMM totals agree within 1.1-1.7%, not 1%. A second profile that counts only GEMM kernels under each
projection's label, bench_profile_default_20261227T064621Z.json, gives the same per-projection times.)

Source: [`bench_profile_default_20261227T053152Z.json`](results/bench_profile_default_20261227T053152Z.json),
the default engine at B=32 and B=128. That is K5, packed prefill, min_admit = max(4, B // 16) and
CUDA graphs. Each batch size has one closed-loop run on 1000 Dolly prompts and a profile of the
graphed decode step at about 150-token contexts. The projections were timed one by one in the same
step run eager, then scaled to the graphed GEMM total; the two agree within 1%.

**Today's decode GEMMs, per step:**

| | B=32 | B=128 |
|---|---|---|
| q + k + v | 1.04 ms (176 MB, q at 222 GB/s, k and v at 97-100 GB/s) | 1.20 ms (q at 194, k and v at 84-85 GB/s) |
| gate + up | 7.16 ms (1,541 MB at 215 GB/s) | 8.05 ms (192 GB/s) |
| down | 3.17 ms (243 GB/s) | 3.49 ms (221 GB/s) |
| o | 0.62 ms | 0.73 ms |
| lm_head | 2.10 ms | 2.24 ms |
| step wall time / GPU time | 18.7 / 17.4 ms | 25.8 / 22.2 ms |
| decode share of the run | 80% | 65% |

**Model.**
- **Fused q/k/v.** It reads the same 176 MB in one GEMM, at q_proj's bandwidth for the point
  prediction and at down_proj's (the step's best GEMM) for the high end. The low end is the same
  as the point: q_proj's bandwidth.
- **Fused gate/up.** It reads the same 1,541 MB. The low end is no gain. The high end is
  down_proj's bandwidth, and the point is halfway.
- Saved time per step, scaled by the decode share of the run, gives the tok/s change. Prefill
  gains are not counted: prefill also runs the fused GEMMs, but it is compute-bound at mid-run
  sizes.

**Prediction.**

| | saved per decode step | tok/s change |
|---|---|---|
| B=32 | 0.66 ms (0.25-1.13) | **+2.8% (+1.1 to +4.8%)** |
| B=128 | 0.83 ms (0.29-1.47) | **+2.1% (+0.7 to +3.7%)** |

**Context.** At B=128 the step spends 3.6 ms outside the graph's GPU work: block-table copies, the
sampler's sync and the Python loop over 128 rows. That is more than the fusion's high end. It is
not this stage's lever, but it is a candidate for the next one.

**What would falsify it.**
- The measured tok/s change, fused against unfused in the same round, falls outside its range.
- The fused GEMMs' time, from a profile of the fused graphed step, saves less than the low end or
  more than the high end.
