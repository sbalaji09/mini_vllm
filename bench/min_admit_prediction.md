# Pre-registered prediction: min_admit sweep

Written 2026-12-25, before any GPU run with min_admit above 4. Stage 1 reports against this file.

Source: `python bench/min_admit_sim.py bench/results/bench_vllm_20261225T055049Z.json`. That file's
K5 variant (`paged_kernel_graphs_packed_gqa`, min_admit=4, 1000 Dolly prompts, cap 128, 3 reps) is
the input.

**Model.** The simulator replays `_admit`'s rule over the 1000 requests with their recorded output
lengths. Prefill forwards cost max(F, c1 × tokens), fitted to the run's logged forwards:
F = 47 ms and c1 = 81 µs/token at B=128, F = 46 ms and c1 = 80 µs at B=32. Decode steps cost the
measured mean: 24.7 ms at B=128 and 18.8 ms at B=32.

The other end of each range scales a step's cost by its running rows, using the Dec 18 batch
sweep. The point predictions assume a constant step cost.

At min_admit=4 the replay matches the recorded run exactly in steps (722, 2,760), admitting steps
(161, 217) and forwards (172, 218). It comes in 2% (B=128) and 1% (B=32) under the measured run
time, so the comparisons below are relative to min_admit=4.

Output lengths are held fixed. A different batch composition changes bf16 results and so, for a
few requests, their length.

**Prediction.**

| B | min_admit | decode steps | prefill forwards | prefill s | run s | tok/s change vs 4 | P99 TTFT s | P99 latency s |
|---|---|---|---|---|---|---|---|---|
| 32 | 4 | 2760 | 218 | 11.9 | 63.8 / 63.2 | +0.0% / +0.0% | 61.0 / 60.6 | 63.2 / 62.7 |
| 32 | 8 | 2913 | 114 | 9.1 | 63.9 / 62.7 | -0.2% / +0.8% | 60.9 / 60.0 | 63.0 / 62.0 |
| 128 | 4 | 722 | 172 | 11.0 | 28.8 / 27.9 | +0.0% / +0.0% | 25.4 / 25.3 | 28.6 / 27.8 |
| 128 | 8 | 729 | 100 | 9.0 | 27.1 / 26.1 | +6.6% / +7.2% | 23.8 / 23.6 | 26.9 / 26.0 |
| 128 | 16 | 746 | 73 | 9.0 | 27.4 / 26.2 | +5.3% / +6.7% | 24.3 / 23.9 | 27.4 / 26.2 |

Each pair: constant decode-step cost / step cost scaled by running rows.

Predicted changes against min_admit=4, same round:

| B | min_admit | prefill forwards | prefill time | decode steps | tok/s | P99 TTFT |
|---|---|---|---|---|---|---|
| 128 | 8 | 172 → 100 | 11.0 → 9.0 s | +1% (722 → 729) | **+6.6% (+6.6 to +7.2%)** | about 1.6 s lower |
| 128 | 16 | 172 → 73 | 11.0 → 9.0 s | +3% (722 → 746) | **+5.3% (+5.3 to +6.7%)** | about 1.1 s lower |
| 32 | 8 | 218 → 114 | 11.9 → 9.1 s | +6% (2,760 → 2,913) | **−0.2% (−0.2 to +0.8%)** | about 0.1 s lower |

**Why.**
- **B=128.** Halving the forwards saves about 2 s of the 47 ms floor. Waiting for 8 free slots
  costs only 7 extra decode steps. At 16, the forwards get large enough that per-token cost
  replaces the floor (prefill time does not drop further), and idle slots add 24 steps, so 16 is
  no better than 8.
- **B=32.** The 2.8 s saved in prefill is spent again on 153 extra decode steps, because slots sit
  idle while the engine waits for 8 of 32 to free.
- **P99 TTFT.** In this closed loop every request is queued at t=0, so TTFT is mostly queueing. It
  falls when the run as a whole gets faster.

**What would falsify it.**
- At min_admit=4, forward counts or decode steps differ from the replay's.
- The measured tok/s change falls outside its range by more than the 1-2% the replay already
  misses the run by.
- P99 TTFT rises instead of falling at B=128.
