# Pre-registered prediction: packed prefill

Written 2026-12-22, before any packed-prefill code ran on a GPU. Stage 4 reports against this file.
(2026-12-23, after the run: the Source command below gained its explicit file argument, because
the newest result file now holds two engine variants. No number changed.)

Source: `python bench/prefill_policy.py bench/results/bench_vllm_20261222T191318Z.json`, over the engine runs in
[`bench_vllm_20261222T191318Z.json`](results/bench_vllm_20261222T191318Z.json)
(`paged_kernel_graphs_bp_min4`, 1000 Dolly prompts, cap 128, 3 reps per B).

**Model.** One prefill forward costs max(F, c1 × tokens + ca × attention entries). F is the host
floor of an eager forward, c1 the cost per token, ca the attention cost per score entry, scaled
from c1 by FLOPs (inferred). Fitted to today's padded runs: F = 31 ms, c1 = 75.3 µs, worst
error 2.4%. F is weakly pinned down, so each number also carries the prediction at F = 0 and at
the Dec 18 profile's 58 ms (a lone prompt's admit). The replay keeps each step's admitted set
and the decode time fixed.

**Padding ratio.** Prefill tokens processed per real prompt token go from 2.56 (B=32) and 2.44
(B=128) to 1.00.

**End to end**, packed prefill with at most 2048 real tokens per forward. Each cell gives the
fit, then (F = 0 / F = 58 ms):

| B | recorded prefill s | predicted prefill s | prefill saved s | run s | tok/s | change | vs vLLM shipped |
|---|---|---|---|---|---|---|---|
| 32 | 22.5 | 9.8 (8.8 / 13.3) | 12.7 (13.7 / 9.2) | 80.9 | 1,229 (1,248 / 1,169) | +19% (+20% / +13%) | 70% (72% / 67%) |
| 128 | 20.9 | 9.5 (8.9 / 12.1) | 11.4 (12.0 / 8.9) | 43.7 | 2,612 (2,665 / 2,422) | +35% (+38% / +25%) | 71% (73% / 66%) |

The tok/s change is against the same engine in the same file. In Stage 4 it is measured
against the old prefill as a separate variant in the same run, and the vLLM ratio against
vLLM rerun in that round.

**What would falsify it.**
- The padding ratio in Stage 4's phases is not 1.00.
- Measured prefill time falls outside 8.8-13.3 s (B=32) or 8.9-12.1 s (B=128).
- The measured per-forward floor is far from 31 ms. Stage 4 records it. A floor near 58 ms
  puts the result at the low end of the range, and leaves about 12 s of floor to attack with
  CUDA graphs or torch.compile for prefill (out of scope here).
