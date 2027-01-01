# Pre-registered prediction: chunked prefill

Written 2026-12-28, before the `mixed_step` GPU run and before any chunked-prefill engine code
exists. The decision this file gates: build K6 (paged attention for multi-token causal queries)
and a mixed decode + prompt-chunk step, or not.

**What chunked prefill can and cannot save.** It runs the same 110,213 prompt tokens, so it saves
no FLOPs. It replaces today's separate prefill forwards with prompt tokens added to decode steps.
That wins only if each added token costs less than it does in today's forwards. Today's prefill
costs 88 µs per prompt token at B=128 (9.7 s in-run) and 117 µs at B=32 (12.9 s), because most
forwards sit on the ~40-47 ms floor
([today](results/bench_host_ab_20261228T183259Z.json), the lean host side that is now the default).
A decode step reads all 3.1 GB of weights for 32 or 128 tokens. If the GEMMs are still limited by
memory bandwidth at B + C tokens, the C extra tokens are nearly free. Once the GEMMs become
compute-bound, each token costs its 3.1 GFLOP at whatever rate the L4 reaches.

**Measurement (`modal run bench/modal_run.py --job mixed_step`).**
`profile_kernel_engine.mixed_step_cost` builds the default engine with B real decode rows (after
40 warm steps, EOS off). It CUDA-graphs one forward over those rows plus C prompt tokens through
the model's own projections, norms and MLP. The rows attend through K5, as in today's step, and
every token's K/V is written to the pool. It times each replay to a sync, for
B ∈ {32, 128} and C ∈ {0, 32, 64, 128, 256, 384, 512}.
The chunk's attention has no kernel yet (that is K6), so the run times it two ways:
- **skipped** (`no_chunk_attention`), the lower bound.
- **dense causal SDPA over the chunk** (`dense_sdpa`, C² entries). That is a whole prompt's
  attention when the chunk is the prompt, and the upper bound for the short Dolly prompts
  (median ~110 tokens).

On CPU fp32 the mixed forward's decode rows match `_decode_forward` exactly, and the chunk's
last-token logits match HF's own forward of the prompt exactly (max abs diff 0.0 for both).
On the GPU, its C=0 replay must come within 3% of the engine's own decode-graph replay, timed in
the same job. Otherwise it measures something else and the result is void.

GPU budget: about 3 GPU-min for the smoke (`--job smoke_mixed_step`, B=32, C ∈ {0, 64}) and 5 for
the run.

**Replay (`python bench/min_admit_sim.py --chunked [mixed_step JSON]`).** The replay uses the same
1000 requests, in order and with their recorded output lengths, from today's engine
(bench_host_ab_20261228T183259Z.json). It uses that file rather than bench_vllm_20261227T062955Z
or bench_admit_20261227T043716Z because those two predate the lean host side. All three hold the
same workload and the same output lengths to within 1%. The replay works as follows:
- A request takes a slot as soon as one frees.
- Each step runs every decode row plus up to `budget` prompt tokens, FIFO, and splits a prompt
  where the budget ends.
- A step costs today's measured decode step plus curve(B, C) − curve(B, 0) for its C prompt
  tokens, interpolated between the measured C.
- The unchunked baseline is the existing `min_admit_sim` replay of today's schedule. Its run time
  comes within 2-6% of the measured run, and its P99 TPOT is 41.6 ms against 45.0 measured at
  B=128.
- Each figure is given at a constant step cost and at a step cost scaled by running rows.

Before the run the curve is a flat prior per prompt token. 40 µs is a GEMM floor (the L4 at about
77 TFLOP/s). 55 µs is the graphed owned prefill from 256 to 512 tokens
(bench_prefill_microbench_20261227T052101Z.json). 70 µs is vLLM shipped's prefill-only pass, 7.0
to 7.6 s for 110,213 tokens. Every prior point is linear, with no free region at small C.

**Prediction (prior, central 55 µs/token, range 40-70 µs; each pair is constant / row-scaled step):**

| | B=32, budget 256 | B=32, budget 512 | B=128, budget 256 | B=128, budget 512 |
|---|---|---|---|---|
| tok/s change | **+12.9% / +12.6%** (+9.3 to +16.4%) | +13.2% / +12.9% (+9.6 to +16.7%) | **+9.7% / +12.1%** (+2.6 to +21.0%) | +12.1% / +13.4% (+4.7 to +22.5%) |
| P99 TPOT, ms (today 26.0 / 45.0 measured, 24.6 / 41.6 simulated) | 24.3 / 24.2 (22.6-25.9) | 24.8 / 24.4 (22.7-26.5) | 37.2 / 36.0 (32.3-41.1) | 51.3 / 46.1 (38.8-59.0) |
| P99 TTFT, s (today 61.0 / 23.7) | 53.0 / 52.8 | 52.8 / 52.7 | 20.5 / 20.0 | 20.0 / 19.7 |

The B=128 result turns on the measured marginal cost. The gain falls below 5% at about 65-70 µs
per prompt token. P99 TPOT does not reach a 25% drop anywhere in the prior. A 512-token budget
raises B=128's P99 TPOT: 89 of its 741 replayed steps carry a full 512-token chunk, and the
requests decoding through them are the slow tail. Budget 256 fills 325 of 763 steps.

**Go / no-go (read off the measured curve, at the `dense_sdpa` bound, both step-cost ends):**
- **Go** (build K6 and the mixed step) if the predicted tok/s gain at B=128 is ≥ 5% for budget 256
  or 512, or the P99 TPOT drop at B=128 is ≥ 25% with a tok/s change ≥ 0.
- **No-go** otherwise, or if the C=0 validity check fails.
- If only the `no_chunk_attention` bound clears 5%, the call depends on K6's attention cost. I
  report that and don't build.

**What the prediction leaves out.**
- The mixed step must itself be CUDA-graphed, one graph per C bucket. An eager mixed step pays the
  ~47 ms host floor every step and loses everything.
- The cost of a padded C bucket is not modelled.
- The chunk's marginal cost is measured at full B rows and applied at any row count.
- vLLM counts decode rows inside its token budget. Here the budget is prompt tokens on top of
  them.
- Output lengths are held fixed. A different batch composition changes bf16 results and so, for a
  few requests, their length.

## Result (2026-12-28, after the run): go, at budget 256

Two runs, each from a clean tree, 0.9 GPU-min each
([run 1](results/bench_mixed_step_20261228T220704Z.json),
[run 2](results/bench_mixed_step_20261228T220926Z.json), [smoke](results/bench_smoke_mixed_step_20261228T220539Z.json)).
Each point is the median of 30 replays, and the two runs agree within 0-4% per point.
The validity check passes: at C=0 the mixed forward runs 17.79 / 22.95 ms (run 1) against the
engine's own decode replay of 17.99 / 22.61 ms, within 1.5%.

**Measured extra cost of C prompt tokens on a decode step** (run 1, dense SDPA bound, ms and µs
per token):

| C | 32 | 64 | 128 | 256 | 384 | 512 |
|---|---|---|---|---|---|---|
| B=32 | +1.8 (57) | +2.5 (39) | +4.9 (38) | +13.3 (52) | +21.9 (57) | +30.9 (60) |
| B=128 | +1.8 (56) | +2.1 (33) | +5.3 (42) | +13.1 (51) | +21.9 (57) | +35.2 (69) |

The first ~64 tokens are cheap, where the step is still limited by weight reads. Past ~128 the
GEMMs turn compute-bound at about 60 TFLOP/s per added token. The chunk's attention, skipped
against dense SDPA, is 0.0-1.5 ms of it.

**Replay on the measured curve** (`python bench/min_admit_sim.py --chunked <run>`; run 1 / run 2,
each figure constant / row-scaled step):

| | predicted (prior, central) | replayed, run 1 | replayed, run 2 |
|---|---|---|---|
| tok/s, B=128, budget 256 | +9.7% / +12.1% | **+12.5% / +15.1%** | +12.7% / +15.3% |
| tok/s, B=128, budget 512 | +12.1% / +13.4% | +10.2% / +11.3% | +8.9% / +9.9% |
| tok/s, B=32, budget 256 | +12.9% / +12.6% | +14.4% / +14.1% | +14.9% / +14.6% |
| P99 TPOT, B=128, budget 256 (41.6 ms simulated today) | 37.2 / 36.0 ms | 36.2 / 35.0 ms (−13%) | 36.0 / 34.8 ms |
| P99 TPOT, B=128, budget 512 | 51.3 / 46.1 ms | 58.3 / 52.8 ms (+40%) | 60.9 / 55.3 ms |

Every replayed figure falls inside the prior's range. The tok/s rule holds: ≥ 5% at B=128 under
the dense bound, at both step-cost ends, for both budgets. The TPOT rule does not hold anywhere. Budget
256 cuts P99 TPOT by 13%, and budget 512 raises it.

**Sensitivities, run 1 (computed from the committed files, not separately committed):**
- *Graph-bucket padding.* If every step pays for the next measured C bucket instead of
  interpolating, B=128 drops to +10.3% (budget 256) and +5.2% (budget 512), and B=32 to +12.1%.
- *Long prompts.* 46% of prompt tokens are in prompts longer than 256 tokens (max 987), whose
  later chunks attend to more than the C² bound covers. Chunking leaves a prompt's total causal
  attention at ΣL²/2 entries, 16.0 M over the 1000 prompts. At SDPA's measured 3.5-14.6 ns per
  entry that is 0.06-0.23 s per run, against the 0.19-0.47 s the replay charged. A K6 at 2-3x
  SDPA's per-entry cost would still be ≤ 0.7 s, about 3% of the run.

**Decision: go, with budget 256.** Budget 512 is dominated: less tok/s once padded, and worse P99
TPOT. The gain is a replay, not an end-to-end run. It assumes the mixed step is CUDA-graphed per C
bucket and that host work per step stays at today's. The engine benchmark in step 3 is what tests
it.

## Stage 3a pre-registration: whole prompts only (2026-12-28, before any engine code)

**Mode.** A prompt of at most 256 tokens takes a slot at admission and waits. Each step runs the
decode rows plus the FIFO prefix of waiting prompts that fits whole into 256 tokens. Those prompts
are packed under a block-diagonal causal mask and padded to a C bucket (32, 64, 128, 256), each
bucket its own CUDA graph. They take their first token from that step. A longer prompt goes through
today's packed prefill in the step it is admitted. No prompt is split, so the chunk needs no
paged attention (no K6).

Replay: `python bench/min_admit_sim.py --chunked --whole <mixed_step JSON>`, each figure constant /
row-scaled step. The dense_sdpa curve is charged at the padded bucket. 88% of prompts are 256 tokens
or shorter, but they hold only 54% of the prompt tokens (59,549 of 110,213). The shortest prompt is
33 tokens, so the 16-prompt cap per step never binds.

| | run 1 curve | run 2 curve | splitting, budget 256 (run 1) |
|---|---|---|---|
| B=128, min_admit = 8 (the rule) | +0.9% / +2.5% | +1.0% / +2.7% | +12.5% / +15.1% |
| B=128, min_admit = 1 | −0.0% / +0.6% | −0.0% / +0.6% | |
| B=32, min_admit = 4 (the rule) | +3.8% / +4.1% | +4.1% / +4.4% | +14.4% / +14.1% |
| B=32, min_admit = 1 | +7.4% / +7.0% | +7.7% / +7.3% | |
| P99 TPOT, B=128, rule (41.6 ms simulated today) | 43.2 / 42.7 ms | 43.1 / 42.7 ms | 36.2 / 35.0 ms |
| P99 TPOT, B=32, min_admit=1 (24.6 ms simulated today) | 28.0 / 28.0 ms | 27.9 / 27.9 ms | 23.7 / 23.6 ms |

**How much of the +12.5% whole prompts keep:** at B=128 under the rule, 7-21% of it (+0.9% to
+2.7%). At B=32, about half of splitting's +14% with min_admit = 1.

Why so little at B=128 (replay, run 1):
- The long prompts are 46% of the prompt tokens. They still go through packed forwards that cost
  82 µs per token: 4.6 s in 68 forwards, against 9.2 s for today's whole prefill.
- The riders add 3.6 s of mixed-step cost. That includes bucket padding: 71,680 padded tokens for
  59,549 real ones.
- Waiting riders hold slots, which lowers the mean decode rows from 113.5 to 108.5, so decode
  takes 0.8 s longer.
- Splitting runs the long prompts on decode steps too, at about 50 µs per token. That is where its
  gain comes from.

**What the replay leaves out, which sets the low end:**
- Host work per mixed step to build the chunk's inputs (ids, positions, segments, slots for up to
  256 tokens): assume 0.2-0.5 ms over 318 mixed steps at B=128 and 736 at B=32.
- Masked SDPA, which can't use the flash kernel, instead of the measured is_causal SDPA: assume up
  to +0.5 ms per mixed step.

At B=128 those cost up to 0.3 s (−1.2%). At B=32, up to 0.7 s (−1.2%).

**Prediction:**

| | point | range |
|---|---|---|
| tok/s, B=128, mixed under the min_admit rule | +1.8% | −0.5% to +2.7% |
| tok/s, B=32, mixed with min_admit = 1 | +7.3% | +5.8% to +7.7% |
| tok/s, B=32, mixed under the rule | +4.1% | +2.6% to +4.4% |
| P99 TPOT, B=128, rule | +3% | 0 to +6% (no TPOT win) |

Each is measured as the same-round change against today's default engine, closed loop, 1000 Dolly
prompts, mean of 3 reps.

**Falsifiers:**
- At B=128, the mixed engine runs more than 1% slower than the default. The cost model or the host
  allowance is wrong.
- At B=32, min_admit = 1 lands outside +5.8% to +7.7%.
- A mixed step's graph replay is not bit-identical to the same step run eager.

**What decides 3b.** The replay already shows that splitting adds 10-14 points over whole prompts
at B=128. 3b goes ahead if 3a's B=32 result (the only gain clearly above noise) lands inside its
range, which supports the cost model that splitting's prediction also rests on.

## Stage 3a result (2026-12-29): inside the range at B=32 with min_admit = 1, above it elsewhere

The round ran in 52.3 GPU-min from a clean tree at 5e4ad32
([round](results/bench_mixed_20261229T020640Z.json)). It ran closed loop with 1000 Dolly
prompts, 3 reps, the variants interleaved within each rep, and every change is computed against
the default in the same rep. Output tokens agree to within 1.0%.

| | predicted | measured (mean ± std of 3 reps) | |
|---|---|---|---|
| tok/s, B=32, min_admit = 1 | +7.3% (+5.8 to +7.7) | **+7.3 ± 0.1%** | inside |
| tok/s, B=32, the rule (4) | +4.1% (+2.6 to +4.4) | +5.0 ± 0.3% | above |
| tok/s, B=128, the rule (8) | +1.8% (−0.5 to +2.7) | +3.2 ± 0.9% (per rep +4.3, +2.8, +2.6) | above |
| tok/s, B=128, min_admit = 1 | −0.0% / +0.6% (replay) | +1.7 ± 1.2% | above |
| P99 TPOT, B=128, rule, closed loop | +3% (0 to +6%) | +2.9% (45.8 vs 44.5 ms) | inside |
| P99 TPOT, B=32, min_admit = 1, closed loop | 28.0 ms replayed, +14% over the replayed 24.6 (not pre-registered as a range) | 28.0 vs 25.4 ms (+10%) | no range to judge |

No falsifier fired. Mixed is not slower at B=128, B=32 with min_admit = 1 is inside its range,
and the GPU suite measured graph replay bit-identical to eager. The misses are all on the high
side, by 0.6-1.1 points. The replay was pessimistic in the smoke too (B=128 on 128 prompts:
replayed −13.9%, measured −7.7%). Why was not measured.

In that file `phases.admitted`, `admitting_steps` and the 2-tuple `mixed_steps` of the mixed runs come
from the harness before a fix: riders, who get their first token inside the decode step, were not
counted as admitted. No number here or in the README reads those fields.

The engine ran the schedule the replay assumed (replay in brackets):
- B=128, rule: 761 steps (763), 331 mixed steps (318), 69 packed forwards (68).
- B=32, min_admit = 1: 2,692 steps (2,687), 754 mixed steps (736), 111 packed forwards (103).
- In-run prefill (admit_s) halved: 9.6 → 5.0 s at B=128 and 12.4 → 5.8 s at B=32.
- The decode phase, which now includes the riders' prefill, grew 16.7 → 20.5 s and 50.0 → 52.5 s.

Costs:
- The mixed graphs take +0.25 GB of peak memory at B=32 and +1.7 GB at B=128.
- Engine setup goes from 1.2 to 6 s at B=32 and from 2.9 to 18 s at B=128, outside the timed
  run.

**Open loop** (N=300 per rate, 3 reps, Poisson; the predicted-best variant per B). The
closed-loop replay could not show this:

| B, rate (req/s) | tok/s change | P99 TPOT, mixed vs default | P99 TTFT, mixed vs default |
|---|---|---|---|
| 32, 4 / 8 / 12 / 14 / 16 | −0.3 / +0.2 / −0.2 / +0.1 / +5.2% | 20.1 vs 25.1 / 23.3 vs 35.0 / 26.3 vs 35.6 / 27.7 vs 35.4 / 26.5 vs 34.5 ms | 0.08 vs 0.10 / 0.09 vs 0.14 / 0.19 vs 0.68 / 0.42 vs 1.00 / 0.94 vs 1.77 s |
| 128, 10 / 20 / 30 / 36 / 40 | −0.7 / +1.8 / +1.5 / +3.3 / +5.1% | 24.7 vs 40.7 / 33.0 vs 58.7 / 41.5 vs 66.2 / 45.7 vs 68.8 / 48.3 vs 70.7 ms | 0.09 vs 0.11 / 0.12 vs 0.15 / 0.18 vs 0.56 / 0.27 vs 0.98 / 0.52 vs 1.15 s |

Below capacity, P99 TPOT drops 20-33% at B=32 and 34-44% at B=128 (−32% at 40 req/s, above capacity), and P99 TTFT drops by up to
3.6x, at the same throughput. Under open load most admissions are one or two short prompts. Today
each pays a ~47 ms prefill forward that stalls every running row; riding, it costs a few ms on
that step. The pre-registered TPOT gate (≥ 25%) was set on the closed-loop replay, where the drop
was 13% for splitting, and closed loop is still +3% here. The open-loop drop is a different
measurement and is reported as one, not as that gate passing.

**3b.** 3a's decisive figure (B=32, min_admit = 1) landed inside its range, and the cost model
erred conservative. The replay puts splitting 9-12 points above whole prompts at B=128 (+12.5% to
+15.3% against +0.9% to +2.7% replayed; +3.2% measured).

## Stage 3b pre-registration: prompts split across steps (2026-12-29, before any K6 code or GPU run)

**Mode.**
- Every admitted prompt waits in `pending`, with its blocks reserved at admission.
- Each step runs the decode rows plus up to 256 prompt tokens, FIFO over `pending`, at most
  MAX_RIDERS = 16 prompts per step. The last prompt taken is split where the budget ends, and
  later steps carry the rest.
- A chunk's queries attend to the prompt's K/V already in the pool and to their own chunk, which
  the step writes before attention. K6 does this: a paged, causal, multi-token version of K5.
- Only a prompt's final chunk yields its first token.
- The packed-prefill path and 3a's whole-prompt masked SDPA are gone from mixed mode. Each step's
  prompt tokens are padded to the next C bucket (32, 64, 128, 256), one CUDA graph per (batch
  bucket, C bucket).

Replay: `python bench/min_admit_sim.py --split <mixed_step JSON>`. It charges each step at the
padded bucket on the dense_sdpa curve. Figures are run 1 curve; run 2 is within 0.6 points.
Constant / row-scaled step.

| | 3b, min_admit = 1 | 3b, the rule | 3a measured |
|---|---|---|---|
| tok/s, B=128 | +10.3% / +12.6% | +8.5% / +12.1% | +1.7% (m1), +3.2% (rule) |
| tok/s, B=32 | +12.1% / +11.8% | +8.0% / +8.6% | +7.3% (m1), +5.0% (rule) |
| P99 TPOT, B=128, closed loop (replayed today 41.6 ms) | 36.2 / 35.6 ms | 36.2 / 34.2 ms | |
| P99 TPOT, B=32, closed loop (replayed today 24.6 ms) | 24.8 / 24.5 ms | 23.9 / 23.6 ms | |

**Calibration from 3a.** The same replay was pessimistic by 0 to 1.5 points: measured minus
replayed was −0.1 (B=32, m1), +1.0 (B=32, rule), +1.5 (B=128, rule) and +1.4 (B=128, m1). So the
high end of each range adds 1.5 points.

**New in 3b, not in the replay, which sets the low end:**
- K6's attention over earlier chunks' K/V. Chunking leaves total causal attention at ΣL²/2 =
  16.0 M entries per run. At SDPA's measured 3.5-14.6 ns per entry that is 0.06-0.23 s, and a K6
  at up to 3x SDPA's per-entry cost is ≤ 0.7 s: −2.5% at B=128, −1.3% at B=32.

**Prediction** (closed loop, 1000 Dolly prompts, 3 reps; change against the default engine in the
same rep):

| | point | range |
|---|---|---|
| tok/s, B=128, split, min_admit = 1 | +11.5% | +7.8% to +14.3% |
| tok/s, B=128, split, the rule (8) | +10.5% | +6.0% to +13.9% |
| tok/s, B=32, split, min_admit = 1 | +12.3% | +10.5% to +14.2% |
| tok/s, B=32, split, the rule (4) | +8.5% | +6.7% to +10.7% |
| P99 TPOT, B=128, min_admit = 1, against the default | −13% | −18% to −8% |
| P99 TPOT, B=32, min_admit = 1, against the default | 0% | −5% to +5% |

**Smoke gate (before the 55-min round).** The smoke runs the same variants closed loop on 128
prompts at B=32 and B=128. I replay that exact workload, the smoke's own records, with this
model. The round continues only if every variant's measured change is at least the replayed
change minus 2 points. In 3a, measured beat replayed by +0.3 to +6.2 points on the smoke, so a
measured change more than 2 points under the replay means the engine is doing something the
model doesn't.

**Falsifiers:**
- B=128 with min_admit = 1 below +7.8%.
- K6's error against fp32 attention larger than bf16 SDPA's on the same gathered cache.
- Any seeded bug that passes its test.

**Condition 3.** If min_admit = 1 measures best at both B=32 and B=128, which the replay
predicts, I propose making mixed mode the default and deleting the min_admit rule. I won't do it
without showing the numbers.

## Stage 3b result (2026-12-29): every figure inside its range

The round ran in 59.8 GPU-min from a clean tree at a34c35a ([round](results/bench_split_20261229T233634Z.json)).
Closed loop: 1000 Dolly prompts, 3 reps, variants interleaved, every change against the default in
the same rep. Output tokens agree to within 0.7%. Before it:
- [The smoke](results/bench_smoke_split_20261229T223552Z.json) passed its gate (`min_admit_sim.py --smoke`).
- [The GPU suite](results/bench_tests_20261229T222855Z.json) passed 45 of 45.
- [The K6 seeded bugs](results/bench_k6_seeded_bugs_20261229T222958Z.json) and
  [the CPU seeded bugs](results/tests_cpu_mixed_seeded_bugs_20261229T223329Z.json) all failed by
  assertion.

| | predicted | measured (mean ± std; per rep) | |
|---|---|---|---|
| tok/s, B=128, min_admit = 1 | +11.5% (+7.8 to +14.3) | **+11.0 ± 1.6%** (+12.9, +10.0, +10.0) | inside |
| tok/s, B=128, the rule (8) | +10.5% (+6.0 to +13.9) | **+12.1 ± 1.3%** (+13.5, +11.3, +11.4) | inside |
| tok/s, B=32, min_admit = 1 | +12.3% (+10.5 to +14.2) | **+12.0 ± 1.0%** (+12.9, +12.3, +10.9) | inside |
| tok/s, B=32, the rule (4) | +8.5% (+6.7 to +10.7) | +8.8 ± 0.8% | inside |
| P99 TPOT, B=128, m1 | −13% (−18 to −8) | −17.6% (37.5 vs 45.5 ms) | inside |
| P99 TPOT, B=32, m1 | 0% (−5 to +5) | −5.0% (24.6 vs 25.9 ms) | inside, at the edge |

The engine took exactly the steps the replay assumed: 764 against 763 (B=128, m1), 787 against 787
(B=128, rule), 2,701 against 2,701 (B=32, m1). Against whole prompts only (3a's round, a different
round on the same GPU type), splitting adds 8.9-9.3 points at B=128 (rule: +3.2% to +12.1%) and
3.8-4.7 at B=32. That is the long prompts' 82 µs per token in packed prefill, the cost the replay
attributed it to.

**Condition 3 (min_admit = 1 everywhere?): not met.**
- B=32: min_admit = 1 is best, +12.0% against +8.8%.
- B=128: the rule beat it in every rep, by 0.6-1.4 points.
- So the rule stays, and mixed mode is not proposed as the default on these numbers.

**Chunk budget at B=128, min_admit = 1.**

| budget | closed-loop tok/s | closed P99 TPOT | open, 36 req/s: tok/s / P99 TPOT / P99 TTFT |
|---|---|---|---|
| default (no mixed steps) | — | 45.5 ms | — / 67.8 ms / 0.91 s |
| 128 | −3.5% | 30.1 ms | +0.9% / 29.9 ms / 0.85 s |
| 256 | +11.0% | 37.5 ms | +3.9% / 33.9 ms / 0.20 s |
| 512 | +3.9% | 52.3 ms | +3.9% / 41.4 ms / 0.16 s |

- 128 tokens per step is too few: the prompts back up, which costs throughput and TTFT.
- 512 pads every bucket up to compute-bound sizes, which costs TPOT.
- 256 sits at the knee, as the gate's replay put it.

**Open loop, min_admit = 1 against the default** (N=300 per rate, 3 reps). P99 TPOT:
- B=128 (10 / 20 / 30 / 40 req/s): 22.4 vs 39.4, 27.2 vs 56.4, 31.1 vs 64.5, 35.6 vs 72.6 ms,
  which is −43% to −52%. P99 TTFT is 0.12 vs 0.11 s at 10 req/s and 0.23 vs 1.23 s at 40.
- B=32 (4 / 8 / 12 / 14 / 16 req/s): −30% to −41%.
- Throughput changes by −0.7% to +8.0%.

**The TPOT gate, again.** Closed loop, the measured P99 TPOT drop is 17.6% (m1) and 21.5% (rule),
against the 25% rule: missed, as the gate's replay said (13%). Under open load it is 43-52% at
B=128. That is a different measurement and is reported as one.

**Costs:**
- Peak memory: +0.08 GB at B=32, +1.6 GB at B=128 (more for budget 512).
- Engine setup: 5.6 s and 15-18 s at startup.

**The vLLM round was cut short.** It put both engines and vLLM in one file. The engine side
finished, and vLLM shipped finished at B=32. Then Modal stopped the app: the local client's
heartbeat failed, and the function call was cancelled. The job writes its file only at the end,
so nothing was committed and no ratio to vLLM is claimed. It used about 20 GPU-min of 3b's
120-minute cap. 3b's total came to about 86 GPU-min, and a rerun (~31) would have left almost no
margin, so it was dropped.
