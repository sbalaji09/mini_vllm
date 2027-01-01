# mini-vLLM

A from-scratch LLM inference engine around Qwen2.5-1.5B-Instruct. I use HuggingFace for the
weights and the layer modules, and I wrote the serving layer: the generation loop, a
continuous-batching scheduler, a paged KV cache with a block allocator, and a Triton
PagedAttention decode kernel. It is a Python-callable engine (`engine.submit(prompt)`,
`engine.run()`). There is no HTTP or OpenAI-compatible API.

Every number below comes from a committed JSON in [`bench/results/`](bench/results/). Each
file records the git SHA, GPU, library versions, every config parameter, and the raw
per-request records. `python bench/report.py` regenerates the tables in this README from those
files. GPU runs are on one NVIDIA L4 on Modal, bf16, greedy decoding, torch 2.12.0+cu130,
triton 3.7.0, transformers 5.10.2.

## Results at a glance

| What | Result | Source |
|---|---|---|
| **Continuous vs static batching on the same engine** (kernel engine, CUDA graphs, batched prefill for both; only the admission policy differs), Poisson arrivals, Dolly, B=32 | **About 1.25× the throughput at the pre-registered P99 latency budget** (the rule reads 1.29× at 8.5 s, 3× the unloaded P99). That budget sits past both policies' steady state, so this is the capacity ratio: 733 vs 908 tok/s with both saturated (1.24×), 1.25× closed loop; static keeps up to about 9 req/s and continuous to about 11. **At every load both sustain (3 to 9 req/s), static's P99 latency is 1.5× to 1.8× continuous's** and its P99 time to first token is 3.0 s or more against 0.10 to 0.49 s. Near static's latency floor the ratio is steep and budget-sensitive (3.0× at 5.1 s, 1.8× at 5.7 s, 1.6× at 6.2 s). See [the section](#continuous-vs-static-at-a-fixed-p99-latency) | [p99](bench/results/bench_p99_20261222T223329Z.json) |
| Continuous vs static batching (`scheduler.py` vs `engine.static_batch_generate`, which differ in more than policy; see the row above for the same-engine comparison), 1000 Dolly prompts, all arriving at once, B=32 | 387.6 ± 1.7 vs 298.1 ± 1.3 output tok/s, **1.30×**. P99 latency 216 s vs 277 s, 1.28× lower | [closed](bench/results/bench_closed_20261218T075054Z.json) |
| Same comparison on the original 16-prompt workload, N=100, B=16 | 255.6 vs 158.6 tok/s, **1.61 ± 0.02×**. P99 latency 1.58× lower | [legacy](bench/results/bench_legacy_20261218T072021Z.json) |
| Continuous vs static under Poisson arrivals, 4 rates | P99 latency 1.8× to 2.0× lower at every rate. Throughput 1.25× and 1.29× once load exceeds static's capacity | [open](bench/results/bench_open_20261218T013632Z.json) |
| Paged vs pad-to-max KV allocation (accounting simulation, no model) | 2.0×, 3.0× and 5.4× more concurrent sequences for 50%, 30% and 10% long sequences. Utilization 46.3%, 39.3%, 16.5% becomes 96.8%, 95.5%, 92.1% | [paging](bench/results/paging_experiment_20261218T010032Z.json) |
| Triton paged decode kernel vs the per-sequence gather it replaces (microbenchmark) | 0.159 vs 15.9 ms, **100×** (fp32). Against SDPA on an already-contiguous cache in bf16, 3.6× | [microbench](bench/results/bench_microbench_20261218T010752Z.json) |
| Full generation through the kernel (`paged_kernel_engine.py`), same 1000 prompts | 570.1 ± 2.6 tok/s eager. 866.9 ± 4.8 tok/s with the decode step replayed from CUDA graphs. The engine started at 212.7 tok/s before its K/V writes were vectorized | [closed](bench/results/bench_closed_20261218T065144Z.json), [profile](bench/results/bench_profile_20261218T054219Z.json) |
| Same, plus batched prefill and admitting 4 requests at a time (`prefill_batch_tokens=8192, min_admit=4`) | **1,034.1 ± 0.9 tok/s: 2.67× the contiguous engine, 3.47× the old static baseline** (most of that is implementation, not scheduling: on the same engine the capacity gap is about 1.25×), P99 latency 80.5 s. Under Poisson load it never costs latency, and at 9 to 12 req/s it halves P99 time to first token | [closed](bench/results/bench_closed_20261218T075054Z.json), [open](bench/results/bench_open_kernel_20261218T072724Z.json) |
| Same engine at batch size 128 instead of 32 | **2,018.1 ± 0.5 tok/s, P99 latency 41.5 s.** `scheduler.py` gets slower as B grows (426.6 tok/s at B=32, 324.9 at B=128), so this is 4.7× its best | [sweep](bench/results/bench_batch_sweep_20261218T201545Z.json) |
| Greedy sampler in one Triton pass (K4: argmax and its logprob per row, no [rows, vocab] fp32 copy) | 2.279 → 0.066 ms at 128 rows, 0.177 → 0.061 ms at 32; argmax identical, logprob within 4.8e-7. In the vLLM comparison the B=128 decode step drops 1.8 to 2.2 ms (33.3 and 33.7 ms in the two old-sampler rounds, 31.4 ms with K4), against the 2.2 ms the microbenchmark predicts; at B=32 the gain is inside host drift | [sampler](bench/results/bench_sampler_microbench_20261222T203632Z.json), [vllm](bench/results/bench_vllm_20261222T191318Z.json) |
| vs real vLLM 0.35.0: same 1000 Dolly prompts as token ids, same L4 type, same round, greedy, cap 128, both sides returning each token's logprob | The default engine **matches vLLM 0.35's throughput at B=128 (101%, within vLLM's 1.1% run-to-run spread) and reaches 85% at B=32, on Qwen2.5-1.5B, one L4, greedy, 128-token cap, the same 1000 Dolly prompts** (vLLM as shipped; 101% and 85% of vLLM with my KV budget too). 3,596.5 vs 3,544.6 tok/s at B=128, 1,464.6 vs 1,732.9 at B=32. The engine before mixed steps, same round: 90% and 77%. See [Against real vLLM](#against-real-vllm) | [vllm](bench/results/bench_vllm_20261230T201758Z.json), [prediction](bench/vllm_split_prediction.md) |
| Decode attention, K5 vs K3: one program per (sequence, KV head) loads each K/V tile once for its 6 query heads, instead of once per query head; same round | **Throughput +9.6% at B=32 (1,187.6 → 1,302.1 tok/s) and +15.6% at B=128 (2,470.0 → 2,855.1)**, decode step 21.1 → 18.8 ms and 31.0 → 24.6 ms, P99 latency 70.0 → 63.9 s and 33.8 → 29.3 s. Attention per step 4.2 → 1.4 ms (B=32) and 11.4 → 4.1 ms (B=128). Error equal to PyTorch's bf16 SDPA. B=32 landed inside its pre-registered ranges; B=128 missed (attention at 2.1× its bandwidth floor, not the predicted 1.2×) | [vllm](bench/results/bench_vllm_20261225T055049Z.json), [profile](bench/results/bench_profile_graph_20261225T051536Z.json), [prediction](bench/attention_prediction.md) |
| Admission threshold, `min_admit` 4 vs 8 vs 16 at B=128 and 4 vs 8 at B=32, same round, closed loop | **8 is 6.6% faster at B=128** (2,842.9 → 3,029.3 tok/s, P99 TTFT 26.4 → 24.6 s); 8 at B=32 changes nothing (−0.25%). B=128 at 16 landed inside its pre-registered range; B=128 at 8 and B=32 at 8 came in under theirs by less than 0.1 points. The default is now `max(4, B // 16)`, fitted to pick the best measured setting at both batch sizes (others untested) | [admit](bench/results/bench_admit_20261227T043716Z.json), [prediction](bench/min_admit_prediction.md) |
| Decode step's host side: graph inputs filled through pinned NumPy buffers instead of rebuilt as Python lists, last tokens kept as ints, one sampler sync, same round | **+2.51% tok/s at B=32 (1,289.0 → 1,321.4) and +5.34% at B=128 (2,990.2 → 3,149.9)**, identical per-request output lengths. The B=128 decode step went from 25.08 to 23.14 ms. Both changes landed inside their pre-registered ranges (+2.2% and +5.4% predicted) | [host A/B](bench/results/bench_host_ab_20261228T183259Z.json), [breakdown](bench/results/bench_decode_host_20261228T181250Z.json), [prediction](bench/decode_host_prediction.md) |
| Packed prefill: each forward runs its prompts back to back without padding, under a block-diagonal causal mask, vs left-padded batches, same round | Prefill tokens per real token 2.56 → **1.00** (B=32) and 2.44 → **1.00** (B=128). In-run prefill 24.0 → 13.7 s and 22.0 → 12.4 s. **Throughput +14.4% at B=32 (996.1 → 1,139.3 tok/s) and +28.3% at B=128 (1,850.9 → 2,374.9)**, P99 latency 83.6 → 73.0 s and 45.3 → 35.1 s. The throughput gain landed inside its pre-registered range, at the slow end; prefill time and absolute tok/s came in outside theirs, because each forward has a 50 ms floor the model put at 31 ms and this round's host ran slower | [vllm](bench/results/bench_vllm_20261223T194204Z.json), [prediction](bench/prefill_prediction.md) |
| Chunked prefill, the default since Dec 31: prompts ride on CUDA-graphed decode steps, 256 prompt tokens per step, split where the budget ends, a chunk attending to its earlier chunks through K6 (a paged multi-token Triton kernel derived from K5), same round | **+12.1% tok/s at B=128 (3,153 → 3,533) and +8.8% at B=32 (1,322 → 1,438)**, closed-loop P99 TPOT 45.5 → 35.7 ms at B=128; under Poisson load P99 TPOT 43-52% lower at B=128 (mixed steps with `min_admit=1` against the old default with the rule). Costs: **+1.6 GB peak memory at B=128** (+0.08 GB at B=32), **startup CUDA-graph capture of about 16 s instead of 3 s at B=128** (6 s instead of 1 s at B=32), and a **prefill-only pass that takes 35-38% longer** (1000 prompts, one output token: 13.0 vs 9.4 s at B=128, 27% lower tok/s; 26% at B=32), where `mixed_budget=None` is the better setting. Every figure landed inside its pre-registered range; the pre-registered closed-loop TPOT gate (25% lower) was missed | [split](bench/results/bench_split_20261229T233634Z.json), [prediction](bench/chunked_prefill_prediction.md) |
| GRPO-shaped rollout, 64 GSM8K prompts × 8 samples, B=128: prompt K/V shared across a prompt's samples | 3,700.2 vs 3,445.8 tok/s (+7.4%), prefill time 3.90 to 1.76 s, **peak KV blocks 25% lower** | [sharing](bench/results/bench_rl_sharing_20261218T212357Z.json) |
| Engine vs trainer logprobs on sampled GSM8K answers (512 × up to 256 tokens, T=1), measured with K3 attention, before K5 became the default | Mean \|Δ\| 0.0128 nats vs a bf16 trainer, 0.0117 vs fp32; ratio outside PPO's [0.8, 1.2] for 0.29% of tokens. The sampled token's rank differs for 1.71% of tokens and the top-1 token for 0.58% (vs the bf16 trainer) | [mismatch](bench/results/bench_mismatch_20261221T051652Z.json) |
| GRPO on GSM8K, 60 steps × 32 prompts × 8 samples, LoRA, one L4, rollouts through the kernel engine (K3, left-padded prefill) | Held-out (500 test problems, greedy): strict 0.322 → **0.752**, mostly learning the answer format. Answer correctness (last number right) **+6 points**, 0.698 → 0.758, significant on a paired test (62 fixed, 32 broken, McNemar z = 3.1); not yet shown to plateau after 60 steps. Not "75% on GSM8K". 64 GPU-minutes | [grpo](bench/results/bench_grpo_20261219T010259Z.json) |
| The engine as the GRPO loop ran it before packed prefill and K5 (`rl_rollout` still measures that configuration): 64 GSM8K prompts × 8 samples sampled at T=1, B=128 | **2,900.3 ± 3.5 tok/s**, vs 3,472.9 ± 37.1 for greedy groups in the same file. A sampled decode step costs 36.1 ms vs 31.6 ms (mean of 3 reps); sampled answers are also 4.8% shorter | [rollout](bench/results/bench_rl_rollout_20261220T210309Z.json) |
| Kernel numerics | fp32 max error ≤ 3.6e-7 (K3), 6.6e-7 (K5). In bf16, K3 is within one bf16 ulp of fp32 math, and K5, which rounds attention probabilities to bf16, has bf16 SDPA's error (max abs 0.0083 both). Over 192 decode steps the engine's logit error vs fp32 is max 1.09 on K3 and 1.15 on K5 against HF bf16's own 1.09 (bound 1.36), top-1 99.48% for all three | [tests](bench/results/bench_tests_20261225T061425Z.json) |

What changed from the previous version of this README: the 1.50× throughput claim holds on
its original workload (1.59×) and shrinks to 1.29× on 1000 real prompts. The absolute
tok/s numbers came in about 30% lower than the June run for every engine, so the ratios hold
while the absolute numbers do not. "Equal memory" only held on the short legacy prompts:
on Dolly, static batching pads every batch to its longest prompt and peaks at 13.8 GB
against 6.1 GB for continuous. The "~0.15 logit error" was one decode step; across 192 steps
the maximum is 0.875 against HF bf16. The kernel engine first measured 0.56× the contiguous
engine; vectorizing its K/V writes and replaying its decode step from CUDA graphs (next
section) made it the fastest engine here.

## Methodology and caveats

- **Engine code moves under old numbers.** Each throughput number was measured at the commit
  its JSON records. Later engine changes apply to every configuration, including
  `SERIAL_EAGER`: since sampling landed, each decode step also computes a full-vocab fp32
  `log_softmax` for the logprobs, and generation stops on `<|endoftext|>` as well as
  `<|im_end|>`; the sampler's uniforms became float64, so seeded samples (the GRPO and mismatch
  results) are reproducible at their recorded commits, not at later ones. Compare engines within
  one result file, or rerun the baseline.
- **Workloads.** `dolly15k`: 1000 prompts sampled with seed 0 from databricks-dolly-15k
  (CC BY-SA 3.0, human-written instructions), prompts up to 1024 tokens. With a 128-token cap,
  outputs run from 3 tokens to the cap, median 98, and 41% hit the cap. `legacy`: the original 16
  hand-written prompts cycled to N=100. [`bench/make_prompts.py`](bench/make_prompts.py)
  rebuilds the prompt files byte for byte from pinned source revisions; the `.meta.json` next
  to each file records the source sha256.
- **Closed loop** means all N requests arrive at t=0. Latency then mostly measures queueing,
  and P99 is close to the total run time. **Open loop** means Poisson arrivals at a fixed rate,
  200 requests per rate. Static's capacity on this workload is about 3.5 req/s and
  continuous's about 4.5 req/s, so the 4.5 and 6.0 req/s points are overload. Their P99 grows
  with N and is not a steady-state number.
- **Equal capacity.** Every engine gets the same maximum batch B. Static batching takes
  whatever has arrived (up to B) whenever it is idle and runs it to completion. A static
  request finishes when its batch returns.
- **One clock for every engine.** The harness steps each continuous engine through the same
  admit, decode, retire sequence its own `step()` uses and stamps first-token and finish times
  itself, so all engines are measured the same way.
- **Repetitions.** 3 runs per configuration, engines interleaved within each run, mean ±
  standard deviation across runs. The run-to-run spread is under 1% in closed loop.
- **Correctness during benchmarks.** Every run asserts that all requests finished with at
  least one token and that the paged engines returned every KV block to the pool.
- **The host CPU matters.** The older engines and the eager kernel engine spend most of each
  step in Python (an eager kernel-engine decode step was 42 ms with 19 ms of GPU work). The
  graphed decode step is mostly GPU time, but prefill and `scheduler.py` still depend on the host
  CPU Modal assigns, which the sandbox does not report. This is the likely reason for the ~30%
  gap from the June numbers. That is an inference, not measured.
- **Open loop predates one change.** The open-loop run is from before `scheduler.py` stopped
  calling `torch.cuda.synchronize()` in its always-on timers. The closed and legacy runs before
  and after that change show no measurable difference (381.5 vs 387.8 tok/s, inside the
  cross-machine spread that also moved unchanged static by 1%). That run did not include the
  kernel engine (see its own open-loop and fixed-P99 runs).
- **Not measured.** The paged-gather engine was not run on the 1000-prompt workload: at about
  85 tok/s one run costs ~16 GPU-minutes, over this round's budget. Its number comes from the
  legacy workload.

## The core ideas

- **Prefill vs decode.** Prefill processes the whole prompt in one pass and is compute-bound.
  Decode emits one token per step and rereads all model weights from HBM each step, so it is
  memory-bound. The KV cache makes decode tractable: cache K and V, which every future query
  reuses, not Q, which is used once.
- **Why batching helps.** Decode pays a fixed cost per step, so batching spreads it across B
  sequences. On a GPU that fixed cost is the weight reload. In this codebase it was also the
  Python work per step, until CUDA graphs made the kernel engine's decode step mostly GPU time
  (see the profile below).
- **Static batching wastes the GPU in two places.** Short prompts get padded to the longest
  one, and short sequences wait until the longest sequence in their batch finishes.
- **Continuous batching** schedules at the token level: it admits and retires sequences every
  step, so no slot idles. **Paging** stores K/V in fixed 16-token blocks with a per-sequence
  block table, the same idea as OS virtual memory, so a sequence never reserves space it does
  not use.

## What I built and what is library

HuggingFace provides the weights and the layer modules. I wrote everything else:

- **Generation loop.** Greedy decode with KV-cache feedback (`engine.py`).
- **Continuous-batching scheduler.** Token-level admit, decode and retire over a persistent
  batched KV cache (`scheduler.py`).
- **Paged KV cache.** Block allocator, per-sequence block table and free-block pool
  (`kv_cache.py`), plus an engine that runs generation through it (`paged_engine.py`).
- **Triton PagedAttention kernel.** Flash-decode with online softmax, block-table reads and
  GQA (`paged_attention.py`), plus an engine that owns the decode forward and runs attention
  through the kernel (`paged_kernel_engine.py`).

## How it got here

**Phase 0, baseline.** A single-request greedy loop, a pad-to-max static-batch baseline and a
metrics harness.

**Phase 1, continuous batching.** The first version kept a separate KV cache per sequence and
re-batched them every step. It lost to static batching on the L4 because most of each step
went to copying caches (measured in June with code that no longer exists, so no number is
given here). The fix was one persistent batched cache, grown in place each step and reshaped
only when batch membership changes. On the legacy workload the scheduler's own timers now
split its time into 76% decode forward, 18% prefill and 6% cache management. On the
1000-prompt Dolly run at B=32 the split is 70%, 18% and 12%.

**Phase 2, paged KV cache.** Fixed 16-token blocks, a block table per sequence and a free
pool. The accounting simulation shows the concurrency gain under a fixed block budget. In
PyTorch, attention needs contiguous K/V, so `paged_engine.py` gathers the blocks into a
contiguous tensor every step. That costs throughput: 83.3 tok/s on the legacy workload, 0.34×
the contiguous engine. Paging in pure PyTorch buys memory, not speed.

**Phase 4, a Triton PagedAttention kernel.** A real PagedAttention kernel attends over the
blocks in place, with no gather. I built it as a ladder (softmax, contiguous flash-decode,
paged, batched with GQA), each step tested against a PyTorch reference. In isolation it is
100× faster than the per-sequence gather it replaces, and 3.6× faster than SDPA over an
already-contiguous cache in bf16. Part of the second number is the kernel skipping padding
that dense SDPA still attends over.

End to end, the engine built around the kernel first ran at 212.7 tok/s, slower than the
contiguous engine's 381.5. The profile showed why
([before](bench/results/bench_profile_20261218T011618Z.json)). The kernel was 2.8 ms of GPU
time per decode step, but the step took 78 ms, and 58% of its host time was a Python loop
writing each row's new K/V into the pool: one small copy per row, per layer, per K/V, 1,792
copies per step at 32 rows. Prefill was worse: `scatter_prompt` copied the prompt one token
at a time, 95% of a 583-token prompt's admission.

The fix is a slot mapping, as in vLLM. Each new token's `(block, offset)` is computed once
per step on the GPU from the block table and sequence lengths
(`kv_cache.last_token_slots`), and each layer writes all rows with one indexed assignment.
Prefill writes all prompt tokens of a layer at once (`PagedKVCache.write_prompt`). A test
checks the new path is bit-identical to the old per-token one on a fragmented pool.
([after](bench/results/bench_profile_20261218T032810Z.json))

| | before | after |
|---|---|---|
| decode step, 32 rows | 77.7 ms | 41.6 ms (`scheduler.py`: 55.5 ms) |
| kernel launches per decode step | 2,962 | 1,235 |
| admission, 46-token prompt | 125 ms | 49 ms |
| admission, 583-token prompt | 1,048 ms | 54 ms |
| closed loop, 1000 Dolly prompts | 212.7 tok/s | 580.8 tok/s |
| legacy workload | 177.5 tok/s | 287.3 tok/s |

Sources: before, [closed](bench/results/bench_closed_20261218T013937Z.json) and
[legacy](bench/results/bench_legacy_20261218T010152Z.json); after,
[closed](bench/results/bench_closed_20261218T040009Z.json) and
[legacy](bench/results/bench_legacy_20261218T033445Z.json).

The gain is largest on Dolly because its long prompts made the per-token prefill copy
dominate. The kernel engine also beats `scheduler.py` there because `scheduler.py` copies
its whole batched cache on every admission and retirement, and pads every row to the longest
sequence in the batch (inferred from its timers: cache management is 12% of its time on this
workload, against 6% on the short legacy prompts). The remaining decode cost is the host
side of the HuggingFace layer calls, 26 of the 42 ms.

**CUDA graphs for the decode step.** After that fix the GPU did 19 ms of work in a 42 ms step:
the rest was Python issuing ~1,235 kernel launches through the HF modules. A CUDA graph
records those launches once and replays them with one call. `DecodeGraphs` in
`paged_kernel_engine.py` captures the decode forward once per batch-size bucket (1, 2, 4, 8,
16, 24, 32) with static input buffers. Each step copies the token ids, sequence lengths and a
fixed-width block table into the buffers and replays the graph. A batch is padded up to the
next bucket with rows that read and write only one reserved scratch block, so padding never
touches real K/V. This is the same design as vLLM's decode graphs.

The decode step went from 41.5 ms to 20.7 ms on 32 rows, about the GPU time, so the step is
no longer host-bound ([profile](bench/results/bench_profile_20261218T054219Z.json)). End to end on the 1000 Dolly prompts, throughput went
from 570.1 to 866.9 tok/s ([closed](bench/results/bench_closed_20261218T065144Z.json)); on the legacy workload, from 299.1 to 504.0 tok/s
([legacy](bench/results/bench_legacy_20261218T055025Z.json)). Capture takes about 1.1 s at engine setup and adds about 0.1 GB of peak
memory. Graph logits are bit-identical to eager ones in a test, including a batch padded from
6 to 8 rows, on K3. On K5, the later default attention kernel, a full bucket is bit-identical too,
but the padded batch differs from eager by up to 0.125 (one bf16 step of a logit; 2 of 16 steps
bit-identical), with the same top-1 at every step ([tests](bench/results/bench_tests_20261225T061425Z.json)).
The kernel isn't the cause, and neither is graph capture
([diagnostic](bench/results/bench_padding_drift_20261225T181818Z.json), [`bench/padding_drift_diag.py`](bench/padding_drift_diag.py)).
The graph matches an eager forward with the graph's exact padding at all 16 steps, on both
kernels; the difference is between running 6 rows and 8. It starts at step 2, in layer 26's
`post_attention_layernorm`: with identical inputs for the 6 real rows, the RMSNorm's output for
them differs by up to 0.0078 between a 6-row and an 8-row batch, whether the 2 extra rows hold
the padding, zeros or random values. The norm's only operation across a row is its mean, so
presumably that reduction sums in a different order for a different row count (inferred, not
measured on its own), and now and then the result rounds differently to bf16; the K/V written
that step carries it forward. K3 saw no such flip in these 16 steps, presumably because its
slightly different values never landed on a rounding boundary. Separately, in one call on
synthetic data, the kernel's output for real rows is bit-identical with and without padding rows
and at block-table widths 63 and 128 ([tests](bench/results/bench_tests_20261225T061425Z.json)). In greedy generation over 24 prompts, 23 match the eager engine exactly and the
one divergence is a bf16 tie ([tests](bench/results/bench_tests_20261218T054417Z.json)).

End to end the gain is 1.5×, not the 2× of the decode step, because prefill is untouched:
each admission is still a batch-1 HuggingFace forward (about 49 ms for a median prompt). At
roughly 1000 such admissions in a 97 s run, prefill is about half the time now (estimated
from the profile medians, not measured end to end). Batched prefill is the next lever.

**Batched prefill.** The harness now times each engine's admit and decode phases. Without
graphs but serial prefill, admission took 42.2 s of a 97 s run on 1000 Dolly prompts, so the estimate
above held ([closed](bench/results/bench_closed_20261218T075054Z.json)). Batching the prefills alone helped little, because in steady state
rows retire one at a time: 1000 admissions spread over about 2,650 steps meant 1.3 requests
per admitting step, so most batches had one request. So batching needs a scheduling policy too. With `min_admit=4`, while rows
are running the engine waits until 4 slots are free (or the queue is shorter than 4) and then
prefills them together. vLLM's `scheduler_delay_factor` makes the same trade.

Admitted requests are sorted by length and prefilled in left-padded groups under a padded-token
budget (8192), one HuggingFace forward per group with `logits_to_keep=1` so a batch of long
prompts doesn't produce a multi-gigabyte logits tensor. One indexed write per layer moves the
whole group's K/V into the pool (`PagedKVCache.write_prompts`).

| per closed-loop run, 1000 Dolly prompts, means of 3 | serial prefill | batched | batched + `min_admit=4` |
|---|---|---|---|
| output tok/s | 868.0 | 915.1 | 1,034.1 |
| time in admission (prefill) | 42.2 s | 36.9 s | 22.9 s |
| time in decode | 54.6 s | 54.6 s | 58.2 s |
| requests admitted per admitting step | 1.3 | 1.3 | 4.7 |

Waiting for free slots costs decode time (about 100 more steps, with slots idle), and admitting
in groups of 8 lost to groups of 4 in a smoke run for that reason ([smoke](bench/results/bench_smoke_prefill_20261218T070826Z.json)). On the legacy
workload the policy gives 510.9 to 650.7 tok/s ([legacy](bench/results/bench_legacy_20261218T072021Z.json)).

The open-loop run checks whether waiting costs time to first token. It doesn't: at low load the
queue is shorter than 4, so admission is immediate. At 9 and 12 req/s P99 TTFT drops from 0.69 to
0.36 s and from 2.62 to 1.46 s, because fewer single-request prefills stall the shared decode
step ([open](bench/results/bench_open_kernel_20261218T072724Z.json)).

Correctness: in fp32 on CPU, a left-padded batched prefill gives each prompt the same K/V as
prefilling it alone to within 8e-6, and a seeded position bug shows up as a 68% error. On GPU in
bf16 the gap is 4.2% at the deepest layer, accumulated rounding that starts at 0 in layer 0. All
8 batched first tokens match serial ones, and in greedy generation over 24 prompts every
divergence from the serial engine is a bf16 tie ([tests](bench/results/bench_tests_20261218T071316Z.json)).

**Packed prefill.** Left padding made batched prefill run 2.56× the real prompt tokens at B=32
(2.44× at B=128): a step mid-run admits about 5 prompts of mixed length, and each pads to the
longest. Packing runs a group as one sequence instead: the prompts back to back, positions
restarting at 0 for each, a 4D boolean mask that is causal inside each prompt and blocks
attention across them, and `logits_to_keep` set to every prompt's last position.
`write_prompts(..., packed=True)` reads each prompt's K/V slice from that one row. It is the
default now (`packed_prefill=True`, `prefill_batch_tokens=2048` real tokens per forward).

The mask has to be passed in 4D. transformers 5.10.2 can derive the block-diagonal mask from
`position_ids` alone, but only when there is no cache, and prefill needs one. With the cache it
silently attends across prompts, as a probe showed (K/V 99% off, the same as a deliberately
crossing mask). Dense attention over the packed length is cheap at these sizes: about 0.3 s per
run by a FLOP estimate, less than the padded batches spent.

Correctness: in fp32 on CPU, one packed forward gives every prompt the K/V (within 1e-4
relative; 8.0e-6 measured on 6 prompts) and first-token logits (within 5e-4; 7.5e-5 measured; [cpu tests](bench/results/tests_cpu_20261223T201211Z.json)) of prefilling
it alone. Four seeded bugs fail the tests: a mask that crosses prompts, positions that don't
restart (logits stay right because RoPE is relative, only the K/V check catches it), every
prompt reading the last prompt's logits, and a K/V write that reads the wrong slice. On GPU in
bf16, greedy generation over 24 prompts matches the padded engine exactly for 16, and every
divergence in the other 8 is a bf16 tie ([tests](bench/results/bench_tests_20261223T190622Z.json)).
End to end it gains 14.4% at B=32 and 28.3% at B=128 ([Against real vLLM](#against-real-vllm)).

**Admission threshold scaled with the batch.** With prefill packed, each forward still costs at
least about 47 ms however few tokens it runs (host time under ~256 tokens, mostly GPU work at a
typical ~500-token admission; see "Tried, not shipped" below). Mid-run at B=128 an admission
brings about 430 real tokens, so most forwards sit near that minimum. Waiting for more free slots
(`min_admit`) means fewer, larger forwards, but slots idle while the engine waits. I predicted
the trade from a replay of the recorded schedule before measuring it
([prediction](bench/min_admit_prediction.md), [`bench/min_admit_sim.py`](bench/min_admit_sim.py)).
The replay reproduces the `min_admit=4` run's 722 steps, 161 admitting steps and 172 forwards
exactly. Then I ran one round, closed loop, 1000 Dolly prompts, 3 reps
([admit](bench/results/bench_admit_20261227T043716Z.json)):

| | B=128, 4 | B=128, 8 | B=128, 16 | B=32, 4 | B=32, 8 |
|---|---|---|---|---|---|
| tok/s | 2,842.9 | **3,029.3 (+6.6%)** | 3,002.5 (+5.6%) | 1,308.0 | 1,304.8 (−0.25%) |
| predicted change | | +6.6% (+6.6 to +7.2%) | +5.3% (+5.3 to +6.7%) | | −0.2% (−0.2 to +0.8%) |
| prefill forwards | 172 | 99 | 75 | 218 | 114 |
| decode steps | 722 | 729 | 745 | 2,760 | 2,918 |
| P99 latency / P99 TTFT | 29.4 / 26.4 s | 27.5 / 24.6 s | 27.7 / 24.8 s | 63.6 / 61.6 s | 63.7 / 61.8 s |

Eight is a small share of 128 slots and a quarter of 32. At B=128, halving the forwards saves
about 2 s of floor, and waiting costs 7 decode steps. At B=32 the 2.7 s saved in prefill goes
back into 158 extra decode steps. The B=128 gain is a mean over 3 reps; paired per rep it was
+5.8%, +5.9% and +8.0%. Against the prediction, 16 at B=128 landed inside its range, and 8 at
B=128 and B=32 came in under theirs by less than 0.1 points.

So the default is `min_admit = max(4, B // 16)`, a rule fitted to pick the best measured setting
at both batch sizes, 8 at B=128 and 4 at B=32. The floor of 4 decides below B=80 and 1/16 above,
so it does not hold the share of idle slots constant (4/32 is 12.5%, 8/128 is 6.25%). Those are its
only two measured points: other batch sizes are untested, interpolated between 32 and 128 and
extrapolated outside. A queue that fits in the free slots is still admitted at once, so a lightly
loaded engine waits for nothing (`tests/test_min_admit.py`). A longer queue can wait a little
longer than before at B ≥ 80. With 4 slots free and 6 queued at B=128, the old default admitted 4
at once; the new one waits for 6. That case is not measured, and the TTFT figures above are closed
loop, where every request queues at t=0.

**The decode step's host side.** With decode replayed from CUDA graphs, the step's remaining
host work sat outside the graph. A breakdown of one step, run piece by piece in the step's own
order, found 3.5 ms of host work at B=128 against 21.7 ms of graph replay, and 1.0 ms against
17.5 ms at B=32 ([breakdown](bench/results/bench_decode_host_20261228T181250Z.json)). Half the
B=128 host time was the block table: every step rebuilt it as a Python list of 128 rows × 128
ints, converted it to a tensor and copied it to the GPU, to change one entry per row every 16
tokens. The rest was 128 per-row tensor slices for the next step's input, a `torch.cat` of them,
and two `.tolist()` syncs.

Now `DecodeGraphs.__call__` fills preallocated pinned host buffers through their NumPy views,
one slice per row, and copies them over without blocking. Rows keep their last token as an int,
and one sync reads the sampled ids and logprobs back (float64 holds both exactly). The GPU work
is unchanged. Measured against the old path in the same round
([host A/B](bench/results/bench_host_ab_20261228T183259Z.json)), with a prediction committed
first ([prediction](bench/decode_host_prediction.md)):

| | B=32 | B=128 |
|---|---|---|
| tok/s | 1,289.0 → 1,321.4 (**+2.51%**; per rep +2.56, +2.67, +2.30%) | 2,990.2 → 3,149.9 (**+5.34%**; per rep +5.88, +5.13, +5.02%) |
| predicted | +2.2% (+1.1 to +3.3%) | +5.4% (+2.7 to +7.6%) |
| decode step | 18.93 → 18.36 ms | 25.08 → 23.14 ms |
| P99 latency / P99 TTFT | 64.5 / 62.5 → 63.0 / 61.0 s | 27.9 / 24.9 → 26.5 / 23.6 s |

Every request produced the same number of tokens on both sides (the A/B records counts, not
ids). On the GPU, greedy and seeded-sampling outputs and
their logprobs matched the old path exactly before it was removed
([tests](bench/results/bench_tests_20261228T182001Z.json)). The host buffers persist across steps, so
when the batch shrinks within a bucket the padding rows must be pointed back at the scratch block,
or they write K/V into retired blocks the pool may have handed to a new sequence. Three seeded bugs
in the input fill fail by assertion ([seeded bugs](bench/results/bench_host_seeded_bugs_20261228T190911Z.json)):
a row's block table one block short and the last tokens in the wrong rows fail the graph-vs-eager
logits test, and dropping the padding rows' reset fails a test that shrinks 8 rows to 6. A logprob
recorded for the wrong row (`zip(live, ids, lps[::-1])` in `_decode_step`) fails the CPU
teacher-forced logprob test ([run](bench/results/tests_cpu_seeded_logprob_rows_20261228T184024Z.json)).

**Batch size.** With host overhead gone, a decode step at 32 rows took about the GPU's own
time, so more rows per step is the next lever: decode rereads all the weights every step
however many rows it serves. Same 1000 Dolly prompts, one host, 3 runs each ([sweep](bench/results/bench_batch_sweep_20261218T201545Z.json)):

| B | kernel engine tok/s | P99 latency | decode step | peak memory | `scheduler.py` tok/s | its step |
|---|---|---|---|---|---|---|
| 32 | 1,075.6 ± 2.9 | 77.4 s | 20.7 ms | 5.1 GB | 426.6 ± 1.3 | 62.6 ms |
| 64 | 1,513.5 ± 0.8 | 55.3 s | 24.8 ms | 6.3 GB | 389.9 ± 0.4 | 130.2 ms |
| 128 | 2,018.1 ± 0.5 | 41.5 s | 30.5 ms | 8.5 GB | 324.9 ± 0.1 | 279.3 ms |

Four times the rows costs the kernel engine 1.5× the step time. `scheduler.py` goes the other
way: its contiguous cache is re-padded and concatenated across the whole batch on every
admission and retirement, and its per-row host work grows with B, so its step time grows
faster than B. Static batching was left out above B=32: its prefill builds full
`[B, L, vocab]` logits, about 19 GB at B=64 on these prompts. (Step times here are decode plus
retire, timed by the harness.)

At B=128 the kernel engine spends 19.7 s admitting and 22.1 s decoding, so prefill is half of
the run again. This run's host was faster than the earlier ones (B=32 here: 1,075.6 vs 1,034.1
tok/s), which is why ratios are only compared within one file. A first attempt at this sweep
was killed by Modal mid-run (SIGTERM) and retried on a new host; its numbers were discarded.

**Prompt-block sharing.** GRPO generates G samples per prompt, and all G start from the same
prompt K/V. `engine.submit_group(prompt, n)` prefills the prompt once and forks the result:
`PagedKVCache.fork` gives each sample a block table that points at the prompt's full blocks
and a private copy of its partial last block. The allocator counts references, so a shared
block returns to the pool when the last sample holding it retires, and freeing a block twice
raises. Tokens are only ever written into a table's last block, which is always private, so no
sample can write into a shared block and no copy-on-write path is needed. vLLM's prefix sharing
works the same way, with hashing to find shared prefixes across unrelated requests.

On a GRPO-shaped rollout ([sharing](bench/results/bench_rl_sharing_20261218T212357Z.json)), 64 GSM8K prompts × 8 samples at B=128 with a 256-token
cap, 3 runs:

| | 8 separate submissions | `submit_group(prompt, 8)` |
|---|---|---|
| output tok/s | 3,445.8 ± 52.4 | 3,700.2 ± 30.1 |
| time in admission (prefill) | 3.90 s | 1.76 s |
| time in decode | 30.6 s | 30.2 s |
| peak KV blocks in use | 2,337 | 1,743 |

The throughput gain is small because on this workload prefill was only about 11% of the run:
GSM8K prompts are short (about 90 tokens) and the answers long. The memory saving is the larger
effect. A prompt is about a quarter of each sequence, and 7 of its 8 copies are gone, so peak KV
use drops by 25%, which leaves room for more concurrent samples under a fixed KV budget.

Decoding is still greedy, so a group's 8 samples are identical here. That keeps decode work nearly
equal on both sides: 118,976 vs 118,128 output tokens, because bf16 noise from a different batch
composition changes the length of a few sequences; tok/s is per token, so the comparison holds. It
also makes a strict test: every shared sample matched its
separately submitted copy token for token over 16 sequences, and two prompts (one with a partial
last block, one without) used 10 KV blocks shared against 28 separate ([tests](bench/results/bench_tests_20261218T211934Z.json)). CPU tests
cover reference counting, the fork layout and tail copy, that a sample growing past its copied
block never touches the shared ones, and that any free order returns every block.

**Sampling and logprobs.** GRPO needs a group's samples to differ and needs the sampling
policy's logprob of every token. `sample()` runs outside the CUDA graph on its logits. Greedy
rows go through one Triton pass (K4, [below](#against-real-vllm)) that returns the argmax and
its logprob. Sampled rows get fp32 `log_softmax(logits / T)`, then one uniform per row from
that request's own CPU
`torch.Generator`, inverted through the CDF of the top-p nucleus. Each sample of a
`submit_group` group draws its own first token from the shared prompt logits. Temperature 0 is
argmax of the raw logits, bit-identical to the greedy engine. The CDF is inverted in vocab
order, in float64. The first version inverted it in probability-sorted order, where two
near-tied tokens swapping places under tiny noise hands a draw to the other token; in vocab
order a CPU test bounds the draws such a swap changes under 1%. On the GPU
the fix is not visible in the first token: same-seed samples changed their first token between
B=128 and a small batch in 4 of 16 sequences before it
([smoke](bench/results/bench_smoke_mismatch_20261218T234515Z.json)) and in 3 of 16 and 5 of 32
after ([mismatch](bench/results/bench_mismatch_20261218T235435Z.json),
[tests](bench/results/bench_tests_20261218T235431Z.json)). The first token's distribution has far more
entropy than the average decode token's (next paragraph), which may be why its draw flips most
often; that wasn't measured. Same seeds in the same
configuration reproduce tokens and logprobs exactly under CUDA graphs. Across batch shapes the
samples diverge, so they are reproducible per configuration, not across configurations.

**Engine vs trainer logprobs.** Measured with K3 attention, before K5 became the default. The
trainer recomputes every sampled token's logprob with a teacher-forced HF forward, and the
policy-gradient ratio is exp(trainer − engine). On 512
sampled GSM8K answers (80k tokens) the two differ by a mean |Δ| of 0.0128 nats against the bf16
trainer and 0.0117 against an fp32 one; 0.29% of tokens have a ratio outside PPO's [0.8, 1.2]
clip range ([mismatch](bench/results/bench_mismatch_20261221T051652Z.json)). They rarely order tokens differently: the sampled token's rank (how many
logits are strictly greater) differs for 1.71% of tokens, the top-1 token for 0.58%, and 0.17%
of sampled tokens were the engine's top-1 but not the trainer's (2.02%, 0.79% and 0.24% against
fp32, where some of the difference is bf16 ties resolving). An fp32 trainer barely helps because the error is the engine's: its bf16
forwards run different kernels and batch shapes than the trainer's (the first token, which no
Triton kernel touches, is as far off as decode tokens of its entropy). The first token's
mismatch is about 3.6× a decode token's (0.046 vs 0.013 mean in [first-token](bench/results/bench_first_token_20261221T031513Z.json)), and it is not
a prefill or padding problem: the first answer token is uncertain far more often. Its
distribution averages 2.03 nats of entropy against 0.47 for the average decode token, since an
answer can open many ways and most later tokens are nearly determined, and the engine-trainer
gap grows with entropy (0.001 below 0.25 nats, about 0.045 around 2 nats). Matched on entropy
(0.25-nat bins, averaged per prompt, since a group's 8 samples share one prefill), the first
token is where decode tokens of the same entropy are: 0.0458 observed against 0.0440 predicted,
a difference of +0.0017 ± 0.0024 over 64 prompts. Prefill batching doesn't explain it either:
against the trainer, prefilling alone, in a large left-padded batch, or batched without padding
all sit 0.047 to 0.048 (in the measured rollout, 44 of 64 prompts were prefilled alone and 20 in
batches of 16 and 4). Prefilling alone is the furthest of the five bf16 paths from fp32: a large
left-padded batch is measurably closer (paired difference 0.020, standard error 0.005,
unexplained); padding alone and batching without padding are within noise. ± is one standard
error throughout.
The GRPO loss uses the engine's logprobs as the behaviour policy, so the
clipped ratio absorbs this instead of assuming the two agree.

**GRPO on GSM8K.** The engine is the rollout engine for a GRPO loop on one L4 (`grpo.py`,
`bench/grpo_run.py`). Each step samples 8 answers for each of 32 train problems at T=1, scores
them by exact match of the final `#### <number>` line, normalizes rewards within each group, and
takes one AdamW step on a token-level clipped policy-gradient loss, no KL term. The policy is the
model plus LoRA (rank 32 on every projection). Full fine-tuning with fp32 Adam state doesn't fit
next to the engine. The CUDA graphs hold the weight tensors by address, so after each step the
LoRA update is merged in place into those tensors (from a saved copy of the base weights, so
small updates don't round away in bf16). The trainer's forward adds a term that is exactly zero
in value and carries the LoRA gradient, so it computes logprobs with the very weights the engine
sampled with. A GPU test checks that graphed logits after a merge equal eager ones and that the
engine's samples track the merged weights ([tests](bench/results/bench_tests_20261218T235431Z.json)).
The merge refuses to run while the engine has requests in flight, and takes about 0.20 s per
step against about 33 s of training ([smoke](bench/results/bench_smoke_grpo_20261221T051407Z.json)).
During training the engine's KV pool stays allocated (6,402 blocks, 2.74 GiB, sized for 128
sequences of 273 + 512 tokens); with it, a step peaks at 14.2 GiB median, 15.0 GiB max, on the
24 GB L4.
Over 60 steps (64 GPU-minutes, about 49 s per step, peak 15 GB) held-out strict accuracy on 500
fixed test problems went from 0.322 to 0.752 and lenient accuracy (last number in the answer)
from 0.698 to 0.758 ([grpo](bench/results/bench_grpo_20261219T010259Z.json)). Most of the strict gain is the answer format: 45.6% of answers used
it at step 0, 98.2% at step 60. The lenient gain is real but small. On the same 500 problems,
62 went from wrong to right and 32 from right to wrong (McNemar z = 3.1). Over steps 48 to 59 about 19 of 32
groups per step gave all 8 samples the same reward, so most of the batch carried no gradient.
The defensible claim is strict 32% → 75%, with answer correctness up 6 points and significant
on a paired test. Lenient accuracy went 0.742, 0.746, 0.758 at steps 40, 50, 60: within one
eval's noise (about 2 points), on one seed, so 60 steps neither show a plateau nor rule one out.

**Throughput of the engine as RL used it** (K3 and left-padded prefill, before packed prefill and
K5; `rl_rollout` still measures that configuration). The other throughput numbers in this
README are greedy. Sampling 64 GSM8K prompts × 8 at T=1 and B=128 runs at 2,900.3 tok/s,
against 3,472.9 for the same groups decoded greedily in the same file ([rollout](bench/results/bench_rl_rollout_20261220T210309Z.json)). Both
runs take 1,020 decode steps; a sampled step costs 36.1 ms against 31.6 ms (mean of 3 reps).
That 4.5 ms is what a
sampled step adds, not profiled separately: float64 exp and cumsum over 128 × 151,936
probabilities, a per-row draw from each request's CPU generator and its copy to the GPU. The
three reps share seeds, so their spread is timing noise, not sampling variance. Both numbers
predate the K4 kernel: then every row, greedy ones included, paid a full fp32 log-softmax, so
part of the greedy 31.6 ms is that cost. A sampled batch does the same work now as it did then,
minus a full-batch argmax; these runs were not repeated. The greedy groups here still produce
exactly the 118,128 tokens of the earlier sharing run.

## Continuous vs static at a fixed P99 latency

The resume claim this project is built around is "N× the throughput of static batching at a fixed
P99 latency budget". Measured on equal machinery, N is **about 1.25× at the pre-registered
budget**, which here is the capacity ratio. The larger and steadier difference is latency:
**at every load both policies sustain, static's P99 latency is 1.5× to 1.8× continuous's**
([file](bench/results/bench_p99_20261222T223329Z.json), 49.4 GPU-minutes).

**The baseline had to be fixed first.** `engine.static_batch_generate`, the static baseline
behind every earlier "vs static" number, differs from the continuous engines in more than
scheduling. It runs plain HF eager forwards with no CUDA graphs. It computes logits for every
prompt position, which is why it peaked at 13.8 GB and could not run above B=32. It syncs the
host once per row per step, and it stops on one end token where the kernel engine stops on
two. So the 3.47× "vs static" above is mostly implementation. The fair baseline is
`paged_kernel_static`: the same kernel engine, kernels, CUDA graphs and batched prefill as
`paged_kernel_graphs_bp_min4`, admitting only into an empty engine, so each batch runs until
its last row finishes. [`tests/test_harness_static.py`](tests/test_harness_static.py) checks
that no request joins a running batch, and fails when the gate is removed.

**Method.** Poisson arrivals at 3 to 13 req/s, 300 requests per rate, 3 reps with the two
policies interleaved in one container on the same arrival seeds. The budget rule was committed
after a smoke run (closed loop plus one 6 req/s point) and before the sweep. A budget is a
multiple of the continuous engine's P99 latency at the lowest rate (2.84 s, its near-unloaded
latency). The headline was to be 3×, with 2× and 5× alongside, plus fixed TTFT budgets. N is
the ratio of the two policies' throughputs where each one's P99 curve crosses the budget,
interpolated linearly.

**What came out.**

- **Where each policy stops keeping up.** The table's latency drift (mean latency of the last
  third of arrivals over the first third) sits near 1.05 while a policy keeps up and climbs
  once its queue grows. Static's climbs from 9 to 10 req/s (1.20, then 1.65); continuous's stays
  flat through 11 req/s (1.10) and climbs at 12 and 13 (1.35, 1.64); these are means over reps,
  and single reps scatter by about 0.15. So static sustains about 9 req/s and continuous about
  11, roughly 1.2× in request rate on this 1 req/s grid. In throughput, with both saturated at
  13 req/s, static delivers 733 tok/s and continuous 908, a 1.24× capacity ratio.
- **Pre-registered headline, 3× (8.5 s): 1.29×.** Static reaches 8.5 s between 10 and 11 req/s,
  already past its capacity. Continuous stays under 8.5 s at every tested rate, but at 12 and
  13 req/s it is past its own capacity too, and its P99 stays under the budget only because a
  300-request run ends. So 1.29× is not a lower bound. With the 1.24× above and the 1.25×
  closed-loop smoke, the capacity ratio is about 1.25×. At 5× both sides run out
  of tested rates, and the 1.24× there is just the ratio at 13 req/s.
- **At equal load the gap is steady.** At every rate both policies sustain (3 to 9 req/s),
  static's P99 latency is 1.52× to 1.77× continuous's. Above that static's queue grows over the
  run and the ratio, up to 1.89× at 13 req/s, depends on run length. Static's P99 time to first
  token is 2.99 s or more at every tested rate, against 0.10 to 0.49 s for continuous up to
  9 req/s. That is the cost of a request arriving mid-batch and waiting for the whole batch.
- **Near static's floor the ratio depends almost entirely on the budget.** Static's P99 is
  already 5.0 to 5.5 s at 3 to 6 req/s, so a budget just above that admits almost no static
  load. The ratio is 3.0× at 5.1 s, 2.3× at 5.4 s, 1.8× at 5.7 s (the pre-registered 2×) and
  1.6× at 6.2 s. I would not quote any one of these as the headline.

**Why static loses.** At 13 req/s, where both are saturated, static decodes 17.7 rows per step
out of 32 slots and continuous 26.6. A step costs only 7% more for the fuller batch (20.8 vs
19.4 ms), because decode is bound by reading the weights, so decode alone runs 1.40× faster
under continuous batching. Admission and prefill cost both policies about the same 7 to 8 s per
run, which dilutes that to about 1.25× end to end. Static's larger prefill batches save it about
1 s of that. vLLM and TGI admit at every step for the same reason, with chunked prefill folding
admissions into the decode step.

## Against real vLLM

With prompts split across decode steps (`mixed_budget=256`, the default since Dec 31; stage 3b
below), my engine matches vLLM 0.35's throughput at B=128 (101%, within vLLM's 1.1% run-to-run spread) and reaches 85% at B=32, on Qwen2.5-1.5B, one L4, greedy, 128-token cap, the same 1000 Dolly prompts. In the same round the engine before mixed steps reached 90% and 77%
(Dec 30, 27.4 GPU-minutes, [file](bench/results/bench_vllm_20261230T201758Z.json)).
- Split engine: 1,464.6 and 3,596.5 tok/s, against vLLM shipped's 1,732.9 and 3,544.6. Per rep it is
  83-86% and 101-102% of shipped, and 84-86% and 99-102% of matched.
- Output tokens agree within 1.1% (1.0% against vLLM shipped).
- Every ratio landed inside the range I pre-registered from earlier rounds
  ([prediction](bench/vllm_split_prediction.md)).
- At B=128 the split engine and vLLM are within run-to-run spread: vLLM shipped's std is 1.1%.
- The job now writes each side's result as it finishes, so a run cut short keeps the sides that
  finished (the one in flight is lost if the local client dies), and it is launched with
  `modal run --detach`. An earlier attempt was cancelled by a client disconnect and left no file.

The rest of this section is the history up to the Dec 27 round. There the engine reached
**75.5% at B=32 and 85.3% at B=128**: K5 decode attention, packed prefill and
`min_admit = max(4, B // 16)`, with 1,302.1 and 3,012.0 tok/s against vLLM shipped's 1,724.9 and
3,532.0 ([file](bench/results/bench_vllm_20261227T062955Z.json)). Against vLLM with my KV budget (matched), it is 78% and 83%; this
round the two vLLM configurations came out 3.5% apart at B=32 (shipped faster) and 2.9% at B=128
(matched faster). The move from 79% at B=128 in the Dec 25 round is partly the admission threshold
(8 now, 4 then; +6.6% tok/s in its own same-round sweep) and partly vLLM shipped running 2.7%
slower than in that round.

Most of the breakdown below comes from the Dec 25 round, which ran the engine on K5 and on K3,
the previous attention kernel, both at `min_admit=4`: 75% and 79% on K5, 68% and 68% on K3. In that
round my engine measured 1,302 and 2,855 tok/s on K5, 1,188 and 2,470 on K3. Its K3 engine was
unchanged from the Dec 23 round and came in 4.2% and 4.0% faster, and vLLM 1.5% and 0.5% faster,
so the Dec 25 host was faster. Every ratio here is within one round for that reason. The two
sides run in separate containers (different images), possibly on different hosts, and the host
CPU is not reported. Read each ratio as good to a few percent.

Seven rounds, each with its file:

| round | what changed | B=32 | B=128 |
|---|---|---|---|
| [Dec 21](bench/results/bench_vllm_20261221T204930Z.json) | first comparison: vLLM returned no logprobs and detokenized | 59% | 52% |
| [Dec 22, 07:12](bench/results/bench_vllm_20261222T071220Z.json) | per-token work matched: vLLM `logprobs=0`, `detokenize=False` | 58% | 51% |
| [Dec 22, 19:13](bench/results/bench_vllm_20261222T191318Z.json) | my sampler's greedy path through the K4 kernel | 59% | 53% |
| [Dec 23](bench/results/bench_vllm_20261223T194204Z.json) | packed prefill (same round, old padded prefill: 58%, 51%) | 66% | 66% |
| [Dec 25](bench/results/bench_vllm_20261225T055049Z.json) | decode attention through K5 (same round, K3: 68%, 68%) | 75% | 79% |
| [Dec 27](bench/results/bench_vllm_20261227T062955Z.json) | the default with `min_admit = max(4, B // 16)` (same round, fused q/k/v and gate/up GEMMs: 75.7%, 85.1%) | 75.5% | 85.3% |
| [Dec 30](bench/results/bench_vllm_20261230T201758Z.json) | prompts split across decode steps through K6, `mixed_budget=256` (same round, the default without it: 77%, 90%) | 85% | 101% |

Matching the work changed two things at once (adding vLLM's logprob, dropping its
detokenization). Together they moved vLLM shipped by −0.6% at B=32 and +1.3% at B=128, inside
cross-round noise, and neither was measured on its own. The K4 round moved my engine's
throughput by +2.1% at B=32 and +4.9% at B=128, but not all of that is K4: its prefill, where K4
only picks each request's first token (tens of milliseconds over a run at most), also took 2.3
to 3.4% less time, so that round's host was faster too. Only the
decode step belongs to K4. At B=128 it went from 33.7 ms (33.3 ms in the Dec 21 round) to
31.4 ms, the 2.2 ms per step the [sampler microbenchmark](#greedy-sampler-k4-kernel-vs-the-torch-path)
predicts, worth about 3.7% of throughput. At B=32 it went from 21.5 to 21.2 ms against
0.12 ms predicted, so the 58% → 59% move there is mostly drift. Greedy output is unchanged:
every request produced the same number of tokens in both rounds. The vLLM round ran before a
guard for fully masked chunks was added to K4; the microbenchmark after it shows the same
kernel time.

**Method.** vLLM is a baseline only. It lives in
[`bench/vllm_baseline.py`](bench/vllm_baseline.py), in its own Modal image with vLLM pinned
to 0.35.0 (which pins torch 2.14; the engine stays on 2.12), and no engine module imports it.
The `vllm` job runs my engine (3 reps per B; the Dec 25 and Dec 27 rounds interleaved two
variants; Dec 27 ran `paged_kernel_graphs_packed_gqa_rule` alone, Dec 30 it and the mixed-step default) and then vLLM on
the same workload:

- the 1000 Dolly prompts as the exact token ids the harness builds (vLLM's own prompt-token
  counter reads 110,213 on every run, as the harness does), bf16, greedy, max_new_tokens=128,
  max_num_seqs = B, all requests submitted at t=0.
- the harness's clock: submission to the last finish, after the same warm-up pass. Model
  load, torch.compile and CUDA-graph capture are not timed. vLLM runs through `AsyncLLM` with
  every request streamed, so its first-token and finish times are stamped on arrival, as the
  harness stamps mine. The prefix cache is reset before each rep.
- output tokens agree to within 1%, under the 2% at which I'd force both to 128 tokens. Dec 27:
  83,994 (B=32) and 83,765 (B=128) for the default engine against 83,793 and 84,083 shipped and
  83,776 and 83,919 matched. Dec 25: 83,994 on K5 and 83,815 on K3 against 83,855 shipped and
  83,968 matched at B=32; 83,994 and 84,050 against 83,563 and 83,795 at B=128.
- the same per-token work. My engine returns the sampled token's fp32 logprob every step
  (the GRPO loop needs it) and never detokenizes. vLLM is asked for `logprobs=0` (the sampled
  token's logprob, no top-k) and `detokenize=False`, and the baseline asserts every token came
  back with a logprob. Both sides stop on either of Qwen's end tokens.

Two vLLM configurations. **Shipped** uses its defaults except max_num_seqs. On the L4 that
resolves to chunked prefill with 8,192 tokens per step, prefix caching with 64-token blocks,
torch.compile with full and piecewise CUDA graphs, and a 9,824-block pool at B=32 (628,736
tokens; 9,696 blocks at B=128). Its memory fraction shows as `null` in the settings below,
which means vLLM chose its own. What it actually took is that pool, and 22.4 to 23.1 GB in
use on the device after each pass.
**Matched** turns prefix caching off, uses 16-token blocks, caps the pool to my engine's block
count with `num_gpu_blocks_override` (2,248 blocks at B=32, 8,968 at B=128; the prefill-only
passes reuse that pool) and sets max_model_len to my engine's 2,048. vLLM refuses to start a
pool that small with its default 32,768. Through Dec 25 the two came out within 1.4% of each other (within 0.7% at B=32);
on Dec 27 they were 3.5% apart at B=32 (shipped faster) and 2.9% at B=128 (matched faster). Qwen's
chat-template prefix is shorter than one 64-token block, so the prefix cache served 0
tokens, and at these batch sizes neither pool fills. The gap is engine efficiency, not
memory. The tables' memory column is not comparable across sides: mine is PyTorch's peak
allocation, vLLM's is the driver's device-wide usage read after each pass (its engine runs in
another process). vLLM 0.35 also ran Qwen2 through its Transformers modeling backend (its
startup log says "Using Transformers modeling backend"; the log is not in the JSON): the same
HF module code my engine calls, with attention swapped for FlashAttention over its paged
cache and q/k/v fused into one projection, all compiled.

**Where the time goes**, from the Dec 25 round (K5 and K3, both at `min_admit=4`; the Dec 27
split for the shipped default follows below). Measured on both sides: the run, the step count, and a
prefill-only pass (every prompt, one output token). Measured on mine only: the time inside
the run spent admitting and prefilling, and each prefill forward's time and token count.
vLLM's chunked prefill shares steps with decode, so its in-run prefill cost is unknown. I
assume it equals its prefill-only pass. It could be lower (prompt chunks ride on decode steps
that read the weights anyway) or higher (mixed steps leave the full CUDA graph), so vLLM's
decode figure and the split below are estimates.

| | B=32, K5 | B=32, K3 | B=32, vLLM shipped | B=128, K5 | B=128, K3 | B=128, vLLM shipped |
|---|---|---|---|---|---|---|
| run | 64.5 s | 70.6 s | 48.0 s | 29.4 s | 34.0 s | 23.0 s |
| prefill-only pass | 9.6 s | 9.7 s | 7.2 s | 9.7 s | 9.7 s | 7.0 s |
| admission + prefill inside the run | 12.5 s | 12.6 s | not separable | 11.6 s | 11.6 s | not separable |
| decode per step | 18.8 ms | 21.1 ms | ≈ 15.0 ms | 24.6 ms | 31.0 ms | ≈ 21.9 ms |
| engine steps | 2,760 | 2,755 | 2,718 | 722 | 723 | 733 |
| TPOT p50 | 22.8 ms | 25.1 ms | 17.4 ms | 41.0 ms | 47.6 ms | 31.9 ms |

Splitting that round's gap with K5 (16.5 s at B=32, 6.4 s at B=128) under that assumption; the
split and the per-forward costs are computed from its file.

- **Prefill, about 33% of the gap at B=32 and 71% at B=128**, the larger share at B=128 in that round.
  Packed prefill runs exactly the 110,213 real prompt tokens, so what is left is a floor per
  forward. Every forward that runs 512 tokens or fewer takes a median 46 ms whatever its size
  (50 ms on the Dec 23 host), and above 1,024 tokens each token costs a steady 81 to 83 µs.
  A step mid-run admits about 5 prompts, a median of about 430 real tokens, so most packed
  forwards sit on the floor: 218 forwards took 11.9 s at B=32. The Dec 18 profile puts most of
  a lone prompt's admit in the eager HuggingFace forward's host time (about 1,300 kernel
  launches issued from Python), the cost CUDA graphs removed from decode, though a typical
  ~500-token admission is mostly GPU work (see "Tried, not shipped" below); the logged time also
  covers the K/V write and the first-token sample. My prefill also still stalls decode, which
  is why TPOT p50 sits above the decode step.
- **Decode, about 67% at B=32 and 29% at B=128.** My decode step costs about 1.25× vLLM's at
  B=32 and 1.12× at B=128 (1.4× and 1.4× on K3). The graphed-step profile on K5
  ([profile](bench/results/bench_profile_graph_20261225T051536Z.json)) splits its GPU time:

  | per step, K5 | B=32 | B=128 |
  |---|---|---|
  | layer GEMMs | 12.10 ms | 13.63 ms |
  | lm_head GEMM | 2.10 ms | 2.24 ms |
  | elementwise, norm, RoPE, residual | 1.88 ms | 2.55 ms |
  | attention (K5) | 1.40 ms | 4.11 ms |
  | K/V writes, sampler, copies | 0.31 ms | 0.45 ms |
  | GPU total / step wall time | 17.8 / 20.0 ms | 23.0 / 26.7 ms |

  The GEMMs are most of it. They run at 66 to 73% of the L4's memory bandwidth (198 to 223 GB/s
  on 3.1 GB of weights), where vLLM fuses q/k/v into one projection and compiles the rest. The
  elementwise kernels torch.compile would fuse are 8 to 11% of the step. The step also spends 2
  to 4 ms outside the graph's GPU work: block-table copies, the sampler's sync and the Python
  loop over rows.

**The shipped default, Dec 27.** With `min_admit = max(4, B // 16)`, the gap to vLLM shipped is
15.9 s at B=32 (prefill 5.5 s, 35%; decode 10.4 s, 65%) and 4.0 s at B=128 (prefill 2.0 s and
decode 2.0 s, 50% each), under the same assumption about vLLM's in-run prefill (full results
below). Admitting 8 at a time cut the B=128 prefill forwards from 172 to 99 and in-run prefill
from 11.6 to 9.6 s. vLLM's prefill-only pass was also 0.6 s slower this round (7.6 against 7.0 s),
and without both changes prefill would still be most of the B=128 gap.

It is not the scheduler. Both sides take about the same number of steps (Dec 27: 2,760 against
2,714 at B=32, 729 against 735 at B=128), so batching decisions match.

**Packed prefill against its prediction.** Before the GPU run I committed a prediction from
replaying the recorded admissions ([prediction](bench/prefill_prediction.md),
[`bench/prefill_policy.py`](bench/prefill_policy.py)). Ranges are the model at a per-forward
floor of 0 and of 58 ms:

| | predicted | measured |
|---|---|---|
| prefill tokens per real token | 1.00 | 1.00 |
| in-run prefill, B=32 | 9.8 s (8.8–13.3) | 13.7 s |
| in-run prefill, B=128 | 9.5 s (8.9–12.1) | 12.4 s |
| tok/s, B=32 | 1,229 (1,169–1,248) | 1,139.3 |
| tok/s, B=128 | 2,612 (2,422–2,665) | 2,374.9 |
| tok/s change, B=32 | +19% (+13 to +20%) | +14.4% |
| tok/s change, B=128 | +35% (+25 to +38%) | +28.3% |
| vs vLLM shipped, B=32 | 70% (67–72%) | 66% |
| vs vLLM shipped, B=128 | 71% (66–73%) | 65.7% |

The padding prediction held and the throughput gains, measured against the padded engine in
the same round, landed inside their ranges, at the slow end. The rest missed. Both prefill times
came in above their ranges, absolute tok/s below (the padded baseline itself ran 3.9% and 4.1%
slower than in the round the model was fitted to), and both vLLM ratios under (B=128 by 0.3
points). Two of the falsifiers the prediction file names fired. The miss is the
floor. The model fitted 31 ms per forward from total admission times, where most padded
forwards were large enough to hide it (refit on this round's padded runs it still says 34 ms).
The logged forwards measure 50 ms, near the Dec 18 profile's 58 ms. Host drift adds a little:
the padded engine's in-run prefill took 24.0 s in this round against the 22.5 s the model was
fitted to. The 2048-token cap per packed
forward was chosen from the model's attention estimate, not measured against 8192.

**K5 decode attention against its prediction.** The graphed-step profile on K3 put attention at
10.1 ms of a 30.7 ms step at B=128, 5.3× the time to read its K/V once at the L4's 300 GB/s
(8.3× at B=32), against 7.8 to 8.6% for the elementwise kernels torch.compile would fuse
([profile](bench/results/bench_profile_graph_20261224T060743Z.json)). K3 runs one program per
query head, so each of the 6 query heads that share a KV head reloads its K/V. K5 runs one
program per sequence and KV head, loads each tile of K/V once, and scores the whole group with
tensor-core dots, rounding attention probabilities to bf16 as FlashAttention does. Its error
equals PyTorch's bf16 SDPA's on the same inputs (max abs 0.0083 both; see the numerical checks
below). Before the end-to-end run I committed a prediction ([prediction](bench/attention_prediction.md)):

| | predicted | measured |
|---|---|---|
| attention per step, B=128 | 2.3 ms (1.9–2.9) | 4.1 ms |
| attention per step, B=32 | 1.0 ms (0.53–2.7) | 1.4 ms |
| decode step, B=128 | 22.9 ms (22.5–23.5) | 24.6 ms |
| decode step, B=32 | 18.6 ms (18.1–20.3) | 18.8 ms |
| tok/s change, B=128 | +19% (+17 to +20%) | +15.6% |
| tok/s change, B=32 | +11% (+4 to +13%) | +9.6% |
| vs vLLM shipped, B=128 | 78% (77–79%) | 79% |
| vs vLLM shipped, B=32 | 73% (69–75%) | 75% |

B=32 landed inside its ranges. B=128 missed on attention, decode step and tok/s change. The
prediction took the microbenchmark's 1.2× of the bandwidth floor, measured on the largest
cases. At the run's 157-token contexts, each of the 256 programs runs only about 5 short tiles
and K5 measured 2.1× the floor. The microbenchmark's small cases fit in the 48 MB L2 and hid
that. The vLLM ratios came in at or above their ranges, because the K3 baseline on this host
ran 4% faster than in the round the prediction used.

**What's left.** On the Dec 27 split, two thirds of the B=32 gap is decode, and the B=128 gap is
half prefill, half decode. In prefill, CUDA graphs were tried and gained little (below): most of
that time is GPU work, not host overhead. Folding prefill into the decode step, as vLLM's chunked
prefill does, is now built behind a flag (stages 3a and 3b below). In decode, fusing
q/k/v and gate/up did not move the step (below). The decode step's host side is leaner now (+2.5%
and +5.3%, above), which this split predates. The step's larger GEMMs still read their weights
at 61 to 81% of the L4's bandwidth (the small k and v projections at about a third), and each
step spends 1.3 to 4.8 ms outside the graph's GPU work (both profiles); how much of either is recoverable is not
measured.

**Chunked prefill: the gate.** Before building anything I measured what a prompt token costs on a
decode step: one CUDA-graphed forward over B real decode rows plus C prompt tokens, through the
model's own GEMMs and MLP. I ran it twice; the runs agree within 4% per point
([run 1](bench/results/bench_mixed_step_20261228T220704Z.json),
[run 2](bench/results/bench_mixed_step_20261228T220926Z.json)). The first ~64 tokens are nearly free,
because the step is still limited by weight reads. From ~128 tokens on, each one costs 38 to 69 µs,
against 88 µs (B=128) and 117 µs (B=32) per prompt token in today's prefill forwards. I replayed the
logged admissions through that cost curve ([prediction and result](bench/chunked_prefill_prediction.md),
`python bench/min_admit_sim.py --chunked`). The two gates I pre-registered came out differently:

| gate (B=128, 256-token budget) | rule | replayed | verdict |
|---|---|---|---|
| throughput | ≥ +5% tok/s | +12.5% to +15.3% | pass |
| P99 TPOT | ≥ 25% lower | 13% lower (41.6 → 36.2 ms) | missed |

A 512-token budget raises P99 TPOT by 40%, and once each step pays for its padded graph bucket it
keeps only +5.2% tok/s. These are predictions from a replay, not engine measurements.

**Whole prompts riding on decode steps (stage 3a).** Splitting a prompt across steps needs
attention from a chunk to the earlier chunks in the paged pool, which is a new kernel. So I first
built the half that needs no new kernel. A prompt of at most 256 tokens took its slot at admission,
then rode whole on a decode step, packed with other waiting prompts under a block-diagonal causal
mask. Each (batch bucket, chunk bucket) was its own CUDA graph, and longer prompts were prefilled as
before. Stage 3b replaced this mode. vLLM's chunked prefill does the same thing without the whole-prompt
restriction: it schedules decode tokens first, then fills the rest of the step's token budget
with prompt tokens.

The replay predicted that this half keeps little of splitting's gain at B=128. The 46% of prompt
tokens that sit in prompts over 256 tokens still go through packed prefill, at 82 µs per token. On
the GPU:
- B=32 with `min_admit=1`: +7.3% tok/s, at the predicted +7.3% (range +5.8% to +7.7%).
- B=128 under the min_admit rule: +3.2%, above the predicted range (−0.5% to +2.7%).
- Closed-loop P99 TPOT rose, as predicted: 10% at B=32 with `min_admit=1` (25.4 → 28.0 ms) and 3%
  at B=128 (44.5 → 45.8 ms).

Under open load the result is different. Below capacity, P99 TPOT fell 20-33% at B=32 and 34-44%
at B=128, and P99 TTFT fell by up to 3.6x, at unchanged throughput. Each lone short admission
used to cost a ~47 ms prefill forward that stalled every running row; riding, it adds a few ms to
one step. The costs are 0.25 GB (B=32) and 1.7 GB (B=128) of peak memory for the extra graphs,
plus 5-15 s more graph capture at startup.
([round](bench/results/bench_mixed_20261229T020640Z.json),
[prediction and result](bench/chunked_prefill_prediction.md); full tables below.)

**Prompts split across decode steps (stage 3b, `mixed_budget=256`, the default since Dec 31).** Every prompt
now rides on decode steps:
- It takes its slot and its blocks at admission.
- Each step runs the decode rows plus up to 256 prompt tokens, FIFO, at most 16 prompts, the last
  one split where the budget ends.
- A chunk's queries attend through K6 to their prompt's K/V already in the pool, earlier chunks'
  and their own, which the step writes before attention.
- Only a prompt's final chunk yields its first token.

K6 is K5 for multi-token causal queries. It runs one program per (chunk, KV head, 16 query tokens),
so the 16 × 6 query rows of a GQA group score each K/V tile once with tensor-core dots. Its error
against fp32 equals PyTorch's own bf16 SDPA's on the same gathered cache: 0.0090 max abs for both.
vLLM's V1 scheduler does the same thing: decode tokens first, then prompt chunks into the rest of
its token budget.

Closed loop, against the old default (separate prefill) in the same rep
([round](bench/results/bench_split_20261229T233634Z.json)). Every figure landed inside the range
I pre-registered from the replay ([prediction and result](bench/chunked_prefill_prediction.md)),
and the engine took exactly the replayed number of steps:

| | tok/s | P99 TPOT |
|---|---|---|
| B=128, min_admit rule (8) | +12.1 ± 1.3% | 35.7 vs 45.5 ms (−21.5%) |
| B=128, `min_admit=1` | +11.0 ± 1.6% | 37.5 vs 45.5 ms (−17.6%) |
| B=32, `min_admit=1` | +12.0 ± 1.0% | 24.6 vs 25.9 ms (−5.0%) |
| B=32, min_admit rule (4) | +8.8 ± 0.8% | 24.0 vs 25.9 ms |

Splitting adds 8.9-9.3 points over whole prompts at B=128, comparing across the two rounds.

- **Budget.** 256 tokens per step is the knee at B=128: 128 gives −3.5% tok/s, and 512 gives +3.9%
  with a higher P99 TPOT (52.3 ms).
- **Open load** (mixed steps with `min_admit=1` against the old default with the rule; the mixed
  default has no open-loop run of its own). P99 TPOT falls 43-52%
  at B=128 and 30-41% at B=32. Throughput is unchanged below capacity and up to 8% higher at 40
  req/s.
- **Closed-loop TPOT gate.** At 25%, it is still missed: 21.5% at best.
- **The min_admit rule.** `min_admit=1` was best at B=32 but not at B=128, where the rule won every
  rep, so the rule stays.
- **Costs, next to the gain.**
  - Peak memory: +1.6 GB at B=128 (+0.08 GB at B=32), mostly one logits buffer per mixed graph.
  - Startup: CUDA-graph capture takes about 16 s instead of 3 s at B=128 (6 s instead of 1 s at
    B=32), outside every timed number.
  - Prefill-only workloads get slower: a pass of 1000 prompts with one output token each takes
    13.0 s against 9.4 s at B=128, and 13.1 s against 9.7 s at B=32
    ([vllm](bench/results/bench_vllm_20261230T201758Z.json)). The likely reason, not profiled: with no
    decode rows to ride on, steps of 256 prompt tokens run slower than the old packed forwards of
    up to 2048. So `mixed_budget=None` suits prefill-dominated loads. The old path stays reachable (`mixed_budget=None`, the
  benchmark variant `paged_kernel_graphs_packed_gqa_rule`).
- **Against vLLM.** In the Dec 30 round this engine matches vLLM 0.35's throughput at B=128 (101%, within vLLM's 1.1% run-to-run spread) and reaches 85% at B=32, on Qwen2.5-1.5B, one L4, greedy, 128-token cap, the same 1000 Dolly prompts (above).

**Tried, not shipped: fused q/k/v and gate/up GEMMs.** A profile of the default engine's graphed
decode step, with each projection timed on its own
([profile](bench/results/bench_profile_default_20261227T053152Z.json)), put the layer GEMMs at
69% of the step's GPU time at B=32 and 61% at B=128, with lm_head another 10-12%. k_proj and
v_proj ran at 84 to 100 GB/s of the L4's 300, and gate/up at 187 to 216 GB/s. A second profile,
counting only GEMM kernels under each projection's label, gives the same per-projection times
(k and v at 82 to 100 GB/s)
([profile](bench/results/bench_profile_default_20261227T064621Z.json)). vLLM fuses q/k/v
into one projection, so I built that and the gate/up fusion. The code is on the unmerged
[`fused-gemms-tried`](https://github.com/sbalaji09/mini_vllm/tree/fused-gemms-tried) branch:
- each layer's q/k/v weights and biases, and its gate/up weights, are concatenated once, before
  graph capture;
- the HF parameters become views of the fused tensors, so the trainer's modules and GRPO's
  in-place LoRA sync write through;
- decode runs one GEMM for each pair.

It passed its tests:
- In fp32 on CPU, the HF parameters share storage with the fused tensors at the right offsets,
  fused decode logits match unfused ones within the test's 1e-4 bound, and the fused engine matches
  `generate()` token for token ([cpu tests](bench/results/tests_cpu_fused_gemms_20261227T064441Z.json),
  run on that branch).
- On the GPU, the fused engine's logit error against fp32 is within 1.25× of HF bf16's own, the
  test's bound (max 1.12 against HF's 1.09; unfused K5 measured 1.15). Graph replay matches eager
  bit for bit, greedy output diverges from unfused only at bf16 ties, and GRPO's sync reaches the
  fused graphs.
- Three seeded bugs each fail: the HF weights as copies instead of views, k and v swapped, and
  fusing after graph capture
  ([tests](bench/results/bench_tests_20261227T054349Z.json),
  [seeded bugs](bench/results/bench_fused_seeded_bugs_20261227T055408Z.json)).

It gains nothing ([vllm](bench/results/bench_vllm_20261227T062955Z.json),
[prediction](bench/fusion_prediction.md)):

| | predicted | measured, same round |
|---|---|---|
| tok/s, B=32 | +2.8% (+1.1 to +4.8%) | +0.23% (per rep 0.00, +0.32, +0.38%) |
| tok/s, B=128 | +2.1% (+0.7 to +3.7%) | −0.18% (per rep −0.12, −0.29, −0.12%) |
| decode step, B=32 (pre-registered saving applied to this round's unfused step) | 18.0 ms (17.6 to 18.4) | 18.70 → 18.59 ms |
| decode step, B=128 (same) | 24.1 ms (23.4 to 24.6) | 24.92 → 24.92 ms |

The decode step saved 0.11 ms at B=32 and nothing at B=128, below even the prediction's low end
(0.25 and 0.29 ms). Why was not measured: the fused step was never profiled, so the prediction
file's second falsifier (the fused GEMMs' own time) is unevaluated.

**Tried, not shipped: CUDA graphs for prefill.** Each eager prefill forward seemed to pay a fixed
~47 ms host floor, so I built a prefill path to capture in CUDA graphs. It is on the unmerged
[`prefill-graphs`](https://github.com/sbalaji09/mini_vllm/tree/prefill-graphs) branch:
- the model's own modules, with SDPA under the packed block-diagonal causal mask;
- K/V written straight into the pool through the slot mapping, with no DynamicCache and no
  `write_prompts` copy;
- logits only at each prompt's last token;
- one graph per packed-token bucket (256 to 2048), with padding tokens that see only themselves and
  write only a scratch slot.

It passed its tests ([tests](bench/results/bench_tests_20261227T052048Z.json), produced on that
branch):
- In fp32 on CPU, every prompt's K/V and first-token logits match prefilling it alone (8.0e-6,
  7.5e-5), padded or not, and nothing outside the prompts' blocks and the scratch slot is written
  ([cpu tests](bench/results/tests_cpu_prefill_graphs_20261227T064413Z.json), run on that
  branch). A mask crossing prompts, positions that don't restart, padding writing a real slot and
  an off-by-one last index each failed those tests when seeded by hand during development; those
  runs are not recorded in a result file.
- On the GPU, graph replay is bit-identical to eager on the same inputs, GRPO's in-place weight
  sync reaches the graphs, and greedy output matches the HF path on 20 of 24 prompts, with the
  other 4 diverging at bf16 ties.

The microbenchmark is why it isn't shipped
([microbenchmark](bench/results/bench_prefill_microbench_20261227T052101Z.json)). One prefill
forward, by real tokens:

| real tokens | HF prefill (today) | owned, eager | owned, graph replay |
|---|---|---|---|
| 64 to 256 | 44 ms | 38 ms | 25 ms (256 bucket) |
| 430 to 512 | 44 ms | 40 to 42 ms | 39 to 40 ms (512 bucket) |
| 768 | 57 ms | 57 ms | 79 ms (padded to 1024) |
| 1,536 | 122 ms | 123 ms | 163 ms (padded to 2048) |

The floor is host time only for forwards under about 256 tokens. At about 500 tokens, the size of
a typical mid-run admission, the forward is about 40 ms of GPU work, so a graph saves little.
Past that, padding to the next bucket makes it slower.

[`bench/prefill_graph_estimate.py`](bench/prefill_graph_estimate.py) scales every forward logged
in a run by the faster of the two owned paths at its size:
- **B=32:** +2.4% tok/s ([vllm](bench/results/bench_vllm_20261225T055049Z.json)).
- **B=128 with `min_admit=8`:** +0.2% ([admit](bench/results/bench_admit_20261227T043716Z.json)). `min_admit` had already removed
  most of the small forwards, which are the only ones graphs help.

## Honest limitations

- Sampled trajectories are reproducible for a fixed configuration only; a different batch
  size changes bf16 logits and so, after a few tokens, the samples.
- The engine and trainer disagree most on high-entropy tokens (about 0.045 mean |Δlogp| near 2
  nats, against 0.013 overall), which are the tokens where sampling explores. The clipped ratio
  absorbs it; nothing here reduces it.
- No HTTP API. Callers use the Python engine directly.
- The older engines (`scheduler.py`, `paged_engine.py`) are host-bound: Python work per step, not
  GPU time, limits their throughput. The kernel engine's graphed decode step is 86 to 93% GPU time
  ([profile](bench/results/bench_profile_default_20261227T053152Z.json)).
- No preemption. When the paged pool runs out, `paged_kernel_engine.py` delays admission
  until blocks free up. Admission reserves every block a sequence can reach (prompt +
  max_new_tokens), so a row never runs out mid-decode; the cost is lower concurrency when most
  answers stop well short of the cap. vLLM instead admits optimistically and preempts.
  `paged_engine.py` still has the old behavior: it leaks the partial blocks or silently drops
  K/V. Benchmarks size the pool so exhaustion cannot happen and assert that no block leaks.
- In `engine.py`, `scheduler.py` and `paged_engine.py`, only `<|im_end|>` stops generation
  (the model also emits `<|endoftext|>`; the kernel engine stops on both), and
  `max_new_tokens=1` yields 2 tokens in `scheduler.py` and `paged_engine.py`.
- In bf16 the kernel engine and `scheduler.py` produce different greedy text for some prompts.
  On 24 prompts, 16 were identical and every divergence happened at a bf16 tie: the two tokens'
  logits differed by 0 or 0.125.
- Static batching cannot run above B=32 on the Dolly prompts (full prefill logits). The
  batch-size sweep compares only the continuous engines.
- By default prompts are prefilled inside CUDA-graphed decode steps, 256 tokens per step. With
  `mixed_budget=None` (the old path), each admission's prefill runs eager and costs at least ~47 ms
  however few tokens it runs; CUDA graphs for that path were tried and gained little (see above).
  One GPU.
- CUDA graphs cover decode and mixed decode + prompt-chunk steps, up to 2048 tokens per sequence
  (the graphs' fixed block-table width). Longer sequences fall back to eager steps.

## Full results

Generated by `python bench/report.py` from the newest committed file of each kind.

### Legacy configuration

Source: [`bench/results/bench_legacy_20261218T072021Z.json`](bench/results/bench_legacy_20261218T072021Z.json) · workload `legacy`, N=100, B=16, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `5369d90`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| static | 158.6 ± 1.9 | 3.09 ± 0.04 | 21.53 ± 0.34 | 31.97 ± 0.40 | 32.33 ± 0.39 | 32.33 ± 0.39 | 16.30 ± 0.29 | 32.01 ± 0.40 | 3564 ± 76 |
| continuous | 255.6 ± 2.6 | 4.82 ± 0.05 | 9.19 ± 0.20 | 17.25 ± 0.22 | 20.43 ± 0.22 | 20.75 ± 0.21 | 7.60 ± 0.20 | 15.65 ± 0.22 | 3551 ± 76 |
| paged_gather | 85.5 ± 0.4 | 1.61 ± 0.01 | 28.98 ± 0.04 | 55.25 ± 0.13 | 61.61 ± 0.25 | 62.00 ± 0.26 | 24.16 ± 0.04 | 50.43 ± 0.03 | 3615 ± 76 |
| paged_kernel | 290.9 ± 4.8 | 5.52 ± 0.09 | 8.13 ± 0.11 | 15.27 ± 0.25 | 17.54 ± 0.29 | 18.12 ± 0.30 | 6.76 ± 0.09 | 13.92 ± 0.23 | 3421 ± 76 |
| paged_kernel_graphs | 510.9 ± 2.3 | 9.70 ± 0.04 | 5.06 ± 0.03 | 8.98 ± 0.05 | 10.06 ± 0.05 | 10.31 ± 0.05 | 4.15 ± 0.02 | 8.39 ± 0.05 | 3455 ± 54 |
| paged_kernel_graphs_bp | 594.0 ± 1.5 | 11.20 ± 0.03 | 3.87 ± 0.02 | 7.61 ± 0.02 | 8.72 ± 0.02 | 8.93 ± 0.02 | 3.07 ± 0.01 | 6.98 ± 0.01 | 3535 ± 30 |
| paged_kernel_graphs_bp_min4 | 650.7 ± 4.0 | 12.52 ± 0.08 | 3.53 ± 0.03 | 6.60 ± 0.06 | 7.99 ± 0.05 | 7.99 ± 0.05 | 2.55 ± 0.02 | 5.88 ± 0.05 | 3549 ± 5 |

continuous ÷ static throughput: 1.61 ± 0.02× · static ÷ continuous P99 latency: 1.58 ± 0.03× (above 1 means continuous is better)  
paged_gather ÷ static throughput: 0.54 ± 0.01× · static ÷ paged_gather P99 latency: 0.52 ± 0.01× (above 1 means paged_gather is better)  
paged_kernel ÷ static throughput: 1.83 ± 0.05× · static ÷ paged_kernel P99 latency: 1.84 ± 0.05× (above 1 means paged_kernel is better)  
paged_kernel_graphs ÷ static throughput: 3.22 ± 0.04× · static ÷ paged_kernel_graphs P99 latency: 3.22 ± 0.04× (above 1 means paged_kernel_graphs is better)  
paged_kernel_graphs_bp ÷ static throughput: 3.74 ± 0.04× · static ÷ paged_kernel_graphs_bp P99 latency: 3.71 ± 0.04× (above 1 means paged_kernel_graphs_bp is better)  
paged_kernel_graphs_bp_min4 ÷ static throughput: 4.10 ± 0.06× · static ÷ paged_kernel_graphs_bp_min4 P99 latency: 4.05 ± 0.06× (above 1 means paged_kernel_graphs_bp_min4 is better)


### Closed loop, N=1000

Source: [`bench/results/bench_closed_20261218T075054Z.json`](bench/results/bench_closed_20261218T075054Z.json) · workload `dolly15k`, N=1000, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `5369d90`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| static | 298.1 ± 1.3 | 3.54 ± 0.02 | 135.97 ± 0.77 | 254.82 ± 1.11 | 276.83 ± 1.13 | 282.45 ± 1.24 | 128.44 ± 0.76 | 268.52 ± 1.11 | 14032 ± 49 |
| continuous | 387.6 ± 1.7 | 4.59 ± 0.02 | 104.96 ± 0.58 | 195.09 ± 0.83 | 216.10 ± 0.96 | 217.74 ± 0.96 | 99.31 ± 0.57 | 210.48 ± 0.89 | 6348 ± 49 |
| paged_kernel_graphs | 868.0 ± 6.6 | 10.33 ± 0.08 | 48.58 ± 0.51 | 87.80 ± 0.73 | 96.22 ± 0.74 | 96.77 ± 0.73 | 45.90 ± 0.49 | 93.62 ± 0.75 | 4539 ± 15 |
| paged_kernel_graphs_bp | 915.1 ± 6.5 | 10.93 ± 0.08 | 45.48 ± 0.31 | 82.92 ± 0.64 | 90.92 ± 0.65 | 91.53 ± 0.65 | 42.94 ± 0.33 | 88.35 ± 0.64 | 5215 ± 0 |
| paged_kernel_graphs_bp_min4 | 1034.1 ± 0.9 | 12.34 ± 0.01 | 40.08 ± 0.08 | 73.15 ± 0.05 | 80.50 ± 0.07 | 81.04 ± 0.07 | 37.95 ± 0.08 | 78.22 ± 0.06 | 5215 ± 0 |

continuous ÷ static throughput: 1.30 ± 0.00× · static ÷ continuous P99 latency: 1.28 ± 0.00× (above 1 means continuous is better)  
paged_kernel_graphs ÷ static throughput: 2.91 ± 0.01× · static ÷ paged_kernel_graphs P99 latency: 2.88 ± 0.01× (above 1 means paged_kernel_graphs is better)  
paged_kernel_graphs_bp ÷ static throughput: 3.07 ± 0.02× · static ÷ paged_kernel_graphs_bp P99 latency: 3.04 ± 0.02× (above 1 means paged_kernel_graphs_bp is better)  
paged_kernel_graphs_bp_min4 ÷ static throughput: 3.47 ± 0.01× · static ÷ paged_kernel_graphs_bp_min4 P99 latency: 3.44 ± 0.01× (above 1 means paged_kernel_graphs_bp_min4 is better)


### Open loop

Source: [`bench/results/bench_open_20261218T013632Z.json`](bench/results/bench_open_20261218T013632Z.json) · workload `dolly15k`, N=200, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `76363e8`


**Offered load 1.5 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| static | 121.0 ± 6.3 | 1.44 ± 0.07 | 8.37 ± 0.24 | 10.54 ± 0.17 | 11.35 ± 0.45 | 11.51 ± 0.48 | 2.84 ± 0.08 | 5.59 ± 0.12 | 5871 ± 613 |
| continuous | 123.9 ± 6.0 | 1.48 ± 0.07 | 4.13 ± 0.15 | 5.94 ± 0.09 | 6.27 ± 0.25 | 6.32 ± 0.23 | 0.07 ± 0.00 | 0.17 ± 0.03 | 3785 ± 42 |

continuous ÷ static throughput: 1.02 ± 0.01× · static ÷ continuous P99 latency: 1.81 ± 0.11× (above 1 means continuous is better)

**Offered load 3.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| static | 223.3 ± 14.3 | 2.65 ± 0.16 | 10.21 ± 0.39 | 13.25 ± 0.94 | 14.41 ± 1.00 | 14.68 ± 1.00 | 3.64 ± 0.27 | 7.79 ± 0.81 | 8814 ± 314 |
| continuous | 238.5 ± 12.6 | 2.83 ± 0.14 | 4.92 ± 0.27 | 6.94 ± 0.27 | 7.62 ± 0.48 | 7.72 ± 0.44 | 0.08 ± 0.00 | 0.19 ± 0.02 | 4199 ± 29 |

continuous ÷ static throughput: 1.07 ± 0.03× · static ÷ continuous P99 latency: 1.89 ± 0.05× (above 1 means continuous is better)

**Offered load 4.5 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| static | 260.6 ± 4.8 | 3.08 ± 0.07 | 16.63 ± 2.50 | 22.51 ± 2.71 | 24.89 ± 3.54 | 25.42 ± 4.09 | 7.92 ± 2.21 | 17.81 ± 2.02 | 11416 ± 231 |
| continuous | 325.2 ± 11.5 | 3.86 ± 0.13 | 7.31 ± 1.00 | 10.66 ± 1.05 | 12.33 ± 2.12 | 12.69 ± 2.02 | 0.13 ± 0.03 | 3.09 ± 1.63 | 4899 ± 121 |

continuous ÷ static throughput: 1.25 ± 0.03× · static ÷ continuous P99 latency: 2.03 ± 0.07× (above 1 means continuous is better)

**Offered load 6.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| static | 265.3 ± 5.8 | 3.15 ± 0.06 | 21.90 ± 0.42 | 30.99 ± 1.85 | 33.37 ± 1.76 | 33.47 ± 1.78 | 11.98 ± 0.38 | 25.08 ± 3.13 | 11683 ± 0 |
| continuous | 341.0 ± 2.8 | 4.03 ± 0.04 | 11.67 ± 1.37 | 17.25 ± 1.78 | 18.36 ± 2.31 | 18.82 ± 2.21 | 2.68 ± 0.88 | 10.95 ± 1.31 | 5167 ± 213 |

continuous ÷ static throughput: 1.29 ± 0.02× · static ÷ continuous P99 latency: 1.83 ± 0.13× (above 1 means continuous is better)


### Open loop, kernel engine admission policy

Source: [`bench/results/bench_open_kernel_20261218T072724Z.json`](bench/results/bench_open_kernel_20261218T072724Z.json) · workload `dolly15k`, N=200, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `5369d90`


**Offered load 3.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs | 251.3 ± 13.5 | 2.97 ± 0.15 | 1.91 ± 0.03 | 2.59 ± 0.04 | 2.93 ± 0.23 | 2.99 ± 0.20 | 0.05 ± 0.00 | 0.13 ± 0.01 | 4300 ± 49 |
| paged_kernel_graphs_bp_min4 | 250.1 ± 12.7 | 2.97 ± 0.15 | 1.82 ± 0.01 | 2.58 ± 0.04 | 2.86 ± 0.13 | 2.93 ± 0.15 | 0.05 ± 0.00 | 0.10 ± 0.00 | 4332 ± 32 |

**Offered load 6.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs | 483.8 ± 22.8 | 5.75 ± 0.28 | 2.28 ± 0.09 | 3.41 ± 0.15 | 3.71 ± 0.32 | 3.82 ± 0.30 | 0.05 ± 0.00 | 0.15 ± 0.02 | 4328 ± 0 |
| paged_kernel_graphs_bp_min4 | 482.1 ± 23.0 | 5.75 ± 0.28 | 2.17 ± 0.07 | 3.27 ± 0.10 | 3.52 ± 0.24 | 3.59 ± 0.28 | 0.05 ± 0.00 | 0.11 ± 0.00 | 4366 ± 0 |

**Offered load 9.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs | 693.6 ± 36.8 | 8.24 ± 0.42 | 2.91 ± 0.02 | 4.44 ± 0.12 | 4.87 ± 0.47 | 5.04 ± 0.45 | 0.07 ± 0.01 | 0.69 ± 0.40 | 4328 ± 0 |
| paged_kernel_graphs_bp_min4 | 697.1 ± 36.5 | 8.30 ± 0.42 | 2.60 ± 0.04 | 3.88 ± 0.06 | 4.16 ± 0.05 | 4.21 ± 0.03 | 0.06 ± 0.00 | 0.36 ± 0.37 | 4383 ± 12 |

**Offered load 12.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs | 795.6 ± 22.2 | 9.42 ± 0.27 | 4.19 ± 0.38 | 5.52 ± 0.61 | 6.38 ± 0.66 | 6.50 ± 0.63 | 0.40 ± 0.31 | 2.62 ± 0.42 | 4328 ± 0 |
| paged_kernel_graphs_bp_min4 | 851.5 ± 39.2 | 10.09 ± 0.44 | 3.29 ± 0.35 | 4.39 ± 0.13 | 4.90 ± 0.43 | 5.17 ± 0.45 | 0.19 ± 0.09 | 1.46 ± 0.45 | 4568 ± 102 |


### Batch-size sweep

Source: [`bench/results/bench_batch_sweep_20261218T201545Z.json`](bench/results/bench_batch_sweep_20261218T201545Z.json) · workload `dolly15k`, N=1000, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `335d02d`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| continuous | 426.6 ± 1.3 | 5.06 ± 0.02 | 94.62 ± 0.42 | 177.43 ± 0.61 | 196.74 ± 0.62 | 197.82 ± 0.62 | 89.49 ± 0.40 | 191.77 ± 0.61 | 6231 ± 60 |
| paged_kernel_graphs_bp_min4 | 1075.6 ± 2.9 | 12.84 ± 0.04 | 38.41 ± 0.12 | 70.28 ± 0.19 | 77.38 ± 0.21 | 77.91 ± 0.21 | 36.35 ± 0.11 | 75.17 ± 0.21 | 5130 ± 60 |

Source: [`bench/results/bench_batch_sweep_20261218T201545Z.json`](bench/results/bench_batch_sweep_20261218T201545Z.json) · workload `dolly15k`, N=1000, B=64, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `335d02d`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| continuous | 389.9 ± 0.4 | 4.65 ± 0.01 | 108.69 ± 0.21 | 197.24 ± 0.25 | 214.33 ± 0.25 | 214.86 ± 0.25 | 97.82 ± 0.19 | 204.08 ± 0.25 | 9009 ± 0 |
| paged_kernel_graphs_bp_min4 | 1513.5 ± 0.8 | 17.98 ± 0.01 | 28.13 ± 0.03 | 50.72 ± 0.03 | 55.32 ± 0.03 | 55.62 ± 0.03 | 24.83 ± 0.02 | 52.29 ± 0.03 | 6349 ± 0 |

Source: [`bench/results/bench_batch_sweep_20261218T201545Z.json`](bench/results/bench_batch_sweep_20261218T201545Z.json) · workload `dolly15k`, N=1000, B=128, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `335d02d`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| continuous | 324.9 ± 0.1 | 3.87 ± 0.00 | 142.56 ± 0.05 | 245.91 ± 0.04 | 258.27 ± 0.05 | 258.67 ± 0.05 | 111.63 ± 0.08 | 236.84 ± 0.04 | 14244 ± 0 |
| paged_kernel_graphs_bp_min4 | 2018.1 ± 0.5 | 23.95 ± 0.01 | 21.48 ± 0.01 | 39.15 ± 0.01 | 41.52 ± 0.01 | 41.75 ± 0.01 | 16.80 ± 0.01 | 37.95 ± 0.01 | 8541 ± 0 |


### Prompt sharing, GRPO-shaped rollout

Source: [`bench/results/bench_rl_sharing_20261218T212357Z.json`](bench/results/bench_rl_sharing_20261218T212357Z.json) · workload `gsm8k_test`, N=64 prompts × 8 samples, B=128, max_new_tokens=256, 3 reps, bfloat16, greedy, NVIDIA L4, git `8ba10fd`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_bp_min4 | 3445.8 ± 52.4 | 14.83 ± 0.23 | 19.04 ± 0.34 | 33.53 ± 0.51 | 34.53 ± 0.52 | 34.53 ± 0.52 | 10.32 ± 0.18 | 27.74 ± 0.47 | 6010 ± 0 |
| paged_kernel_graphs_bp_min4_shared | 3700.2 ± 30.1 | 16.04 ± 0.13 | 16.71 ± 0.13 | 30.92 ± 0.25 | 31.93 ± 0.26 | 31.93 ± 0.26 | 8.62 ± 0.07 | 25.28 ± 0.18 | 5420 ± 0 |


### GRPO on GSM8K

Source: [`bench/results/bench_grpo_20261219T010259Z.json`](bench/results/bench_grpo_20261219T010259Z.json) · 60 steps × 32 GSM8K train prompts × 8 samples (T=1), max_new_tokens=512, LoRA r=32 α=32 on q/k/v/o/gate/up/down, AdamW lr=2e-05, clip 0.2, no KL, NVIDIA L4, git `63d262e`, 64 GPU-min. Eval: greedy on 500 fixed GSM8K test problems; strict = final line `#### <number>` and the number is right, lenient = last number in the answer is right.

| step | strict acc | lenient acc | format rate | mean answer tokens | hit cap |
|---|---|---|---|---|---|
| 0 | 0.322 | 0.698 | 0.456 | 185 | 1 |
| 10 | 0.690 | 0.712 | 0.966 | 208 | 4 |
| 20 | 0.716 | 0.716 | 0.984 | 202 | 5 |
| 30 | 0.720 | 0.720 | 0.990 | 218 | 4 |
| 40 | 0.742 | 0.742 | 0.992 | 221 | 3 |
| 50 | 0.742 | 0.746 | 0.984 | 234 | 4 |
| 60 | 0.752 | 0.758 | 0.982 | 213 | 4 |

Strict, step 0 to 60 on the same problems: 227 wrong became right, 12 right became wrong (McNemar z = 13.9).  
Lenient, step 0 to 60 on the same problems: 62 wrong became right, 32 right became wrong (McNemar z = 3.1).  

| steps | train reward | groups with one reward | answer tokens | engine−trainer mean \|Δlogp\| | ratio outside [0.8, 1.2] | grad norm | rollout s | train s | peak GPU GB |
|---|---|---|---|---|---|---|---|---|---|
| 0–5 | 0.429 | 4.7/32 | 167 | 0.0110 | 0.23% | 0.102 | 19.0 | 33.5 | 14.4 |
| 6–11 | 0.613 | 5.0/32 | 177 | 0.0102 | 0.21% | 0.097 | 20.0 | 35.2 | 14.4 |
| 12–17 | 0.691 | 9.8/32 | 177 | 0.0098 | 0.20% | 0.101 | 19.8 | 29.5 | 14.5 |
| 18–23 | 0.727 | 11.5/32 | 192 | 0.0088 | 0.25% | 0.098 | 20.3 | 30.2 | 14.4 |
| 24–29 | 0.760 | 14.8/32 | 212 | 0.0080 | 0.29% | 0.102 | 21.7 | 27.0 | 14.5 |
| 30–35 | 0.803 | 16.0/32 | 209 | 0.0070 | 0.28% | 0.099 | 21.5 | 25.2 | 14.4 |
| 36–41 | 0.814 | 14.3/32 | 206 | 0.0070 | 0.29% | 0.102 | 21.7 | 27.1 | 15.0 |
| 42–47 | 0.829 | 18.3/32 | 224 | 0.0075 | 0.31% | 0.107 | 22.7 | 22.7 | 14.5 |
| 48–53 | 0.822 | 19.5/32 | 218 | 0.0068 | 0.33% | 0.110 | 22.9 | 20.9 | 14.5 |
| 54–59 | 0.842 | 18.0/32 | 209 | 0.0068 | 0.39% | 0.114 | 21.6 | 22.3 | 14.4 |

### GRPO-shaped rollout, sampled

Source: [`bench/results/bench_rl_rollout_20261220T210309Z.json`](bench/results/bench_rl_rollout_20261220T210309Z.json) · workload `gsm8k_test`, N=64 prompts × 8 samples, B=128, max_new_tokens=256, 3 reps, bfloat16, greedy except `paged_kernel_graphs_bp_min4_shared_t1` sampled at T=1, NVIDIA L4, git `f950df3`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_bp_min4_shared | 3472.9 ± 37.1 | 15.05 ± 0.16 | 17.90 ± 0.23 | 32.98 ± 0.36 | 34.02 ± 0.36 | 34.02 ± 0.36 | 9.27 ± 0.11 | 27.04 ± 0.31 | 5493 ± 0 |
| paged_kernel_graphs_bp_min4_shared_t1 | 2900.3 ± 3.5 | 13.21 ± 0.02 | 20.73 ± 0.12 | 36.90 ± 0.05 | 38.76 ± 0.05 | 38.76 ± 0.05 | 11.06 ± 0.06 | 31.31 ± 0.10 | 5726 ± 0 |


### Engine vs trainer logprob mismatch

Source: [`bench/results/bench_mismatch_20261221T051652Z.json`](bench/results/bench_mismatch_20261221T051652Z.json) · `gsm8k test + system prompt`, 64 prompts × 8 samples, B=128, max_new_tokens=256, T=1.0, top_p=1.0, 79697 output tokens, NVIDIA L4, git `b2c1528`. delta = engine logprob − teacher-forced HF logprob; ratio = exp(delta); rollout 32 s, recompute 71 s

| trainer | mean delta | mean \|delta\| | p50 | p90 | p99 | p99.9 | max | ratio p0.1% | p1% | p50% | p99% | p99.9% | ratio outside [0.8, 1.2] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16 (bfloat16) | 6.15e-04 | 1.28e-02 | 3.3e-04 | 4.6e-02 | 1.2e-01 | 2.4e-01 | 7.86e-01 | 0.8199 | 0.8969 | 1.0000 | 1.1226 | 1.2466 | 0.287% |
| fp32 (float32) | 4.42e-04 | 1.17e-02 | 6.4e-04 | 3.8e-02 | 1.2e-01 | 2.3e-01 | 7.44e-01 | 0.8305 | 0.9116 | 1.0000 | 1.1027 | 1.2249 | 0.186% |

| trainer | slice | tokens | mean \|delta\| | p99 \|delta\| |
|---|---|---|---|---|
| bf16 | 0-31 | 16188 | 1.75e-02 | 1.41e-01 |
| bf16 | 32-127 | 39571 | 1.23e-02 | 1.24e-01 |
| bf16 | 128+ | 23938 | 1.05e-02 | 1.21e-01 |
| bf16 | prefill (position 0) | 512 | 4.58e-02 | 1.67e-01 |
| bf16 | decode | 79185 | 1.26e-02 | 1.24e-01 |
| fp32 | 0-31 | 16188 | 1.78e-02 | 1.56e-01 |
| fp32 | 32-127 | 39571 | 1.07e-02 | 1.13e-01 |
| fp32 | 128+ | 23938 | 9.22e-03 | 1.05e-01 |
| fp32 | prefill (position 0) | 512 | 6.96e-02 | 2.43e-01 |
| fp32 | decode | 79185 | 1.13e-02 | 1.18e-01 |

| trainer | per-sequence summed delta: mean | mean \|sum\| | p50 \|sum\| | p90 | p99 | max \|sum\| |
|---|---|---|---|---|---|---|
| bf16 | 9.57e-02 | 3.13e-01 | 2.4e-01 | 6.8e-01 | 1.2e+00 | 1.74e+00 |
| fp32 | 6.88e-02 | 2.79e-01 | 2.3e-01 | 6.0e-01 | 9.5e-01 | 1.25e+00 |

| trainer | sampled token's rank differs | top-1 differs | sampled token was the engine's top-1, not the trainer's |
|---|---|---|---|
| bf16 | 1.71% | 0.58% | 0.17% |
| fp32 | 2.02% | 0.79% | 0.24% |

Rank = how many logits are strictly greater; bf16 logits tie often, so against the fp32 trainer some rank differences are ties resolving. The rollout time includes reading the engine's ranks.

**Batch composition**: the same 16 seeded sequences at B=128 and B=8. 3/16 produce identical tokens; the rest first diverge at positions [0, 1, 2, 4, 13, 16, 18, 32, 41, 42, 48, 77, 96]. Over the 665/1758 tokens before each divergence, engine logprobs differ by mean 1.26e-02, p99 1.22e-01, max 2.40e-01.

### First-token mismatch: where it comes from

Source: [`bench/results/bench_first_token_20261221T031513Z.json`](bench/results/bench_first_token_20261221T031513Z.json) · 128 GSM8K test prompts with the system prompt, NVIDIA L4, git `1b208b8`. Each path's first-token log-softmax against a reference (fp32 alone, or the bf16 trainer): \|Δ\| at one token per prompt sampled from the fp32 distribution, \|Δ\| at the reference's argmax, and total variation.

| path | vs | mean \|Δ\| sampled | p90 | max | mean \|Δ\| argmax | mean TV |
|---|---|---|---|---|---|---|
| A_engine_batched | fp32 alone | 0.0572 | 0.1257 | 0.3132 | 0.0411 | 0.0280 |
| B_engine_alone | fp32 alone | 0.0773 | 0.1697 | 0.4290 | 0.0554 | 0.0356 |
| C_batched_no_padding | fp32 alone | 0.0713 | 0.1474 | 0.3196 | 0.0514 | 0.0334 |
| P_padded_alone | fp32 alone | 0.0727 | 0.1502 | 0.3231 | 0.0601 | 0.0365 |
| D_trainer | fp32 alone | 0.0697 | 0.1457 | 0.3074 | 0.0510 | 0.0327 |
| A_engine_batched | trainer (bf16) | 0.0479 | 0.1053 | 0.1683 | 0.0415 | 0.0258 |
| B_engine_alone | trainer (bf16) | 0.0474 | 0.1026 | 0.2548 | 0.0383 | 0.0246 |
| C_batched_no_padding | trainer (bf16) | 0.0477 | 0.1044 | 0.2069 | 0.0416 | 0.0245 |

Distance to fp32, each path minus prefilling alone, paired per prompt: A_engine_batched -0.0201 ± 0.0052, C_batched_no_padding -0.0060 ± 0.0049, P_padded_alone -0.0046 ± 0.0048, D_trainer -0.0076 ± 0.0048.

Rollout (512 sequences, 79697 tokens, T=1, prefill batches of [16, 4, 1] prompts, 44 of 46 alone): engine−trainer mean \|Δ\| 0.0458 at token 0 (mean entropy 2.03 nats), 0.0126 for decode tokens (mean entropy 0.47).

Entropy-matched, per prompt (64 prompts; a group's samples share one prefill): token 0 observed 0.0458 vs 0.0440 predicted from decode tokens of the same entropy, difference +0.0017 ± 0.0024 (standard error).

| entropy (nats) | token 0: n | prompts | mean entropy | mean \|Δ\| | decode: n | mean entropy | mean \|Δ\| |
|---|---|---|---|---|---|---|---|
| 0.00–0.25 | 0 | 0 | – | – | 46257 | 0.04 | 0.0009 |
| 0.25–0.50 | 0 | 0 | – | – | 6586 | 0.37 | 0.0109 |
| 0.50–0.75 | 8 | 1 | 0.63 | 0.0089 | 6383 | 0.63 | 0.0220 |
| 0.75–1.00 | 14 | 2 | 0.92 | 0.0349 | 5166 | 0.87 | 0.0282 |
| 1.00–1.25 | 2 | 1 | 1.01 | 0.0068 | 4164 | 1.12 | 0.0342 |
| 1.25–1.50 | 32 | 4 | 1.41 | 0.0525 | 3196 | 1.37 | 0.0381 |
| 1.50–1.75 | 14 | 2 | 1.64 | 0.0477 | 2326 | 1.62 | 0.0413 |
| 1.75–2.00 | 102 | 16 | 1.90 | 0.0442 | 1766 | 1.87 | 0.0427 |
| 2.00–2.25 | 237 | 33 | 2.13 | 0.0510 | 1197 | 2.12 | 0.0453 |
| 2.25–2.50 | 71 | 11 | 2.35 | 0.0308 | 810 | 2.36 | 0.0484 |
| 2.50–2.75 | 24 | 3 | 2.65 | 0.0586 | 529 | 2.61 | 0.0480 |
| 2.75–3.00 | 8 | 1 | 2.84 | 0.0408 | 346 | 2.87 | 0.0520 |
| 3.00–3.25 | 0 | 0 | – | – | 194 | 3.11 | 0.0530 |
| 3.25–3.50 | 0 | 0 | – | – | 120 | 3.35 | 0.0545 |
| 3.50–3.75 | 0 | 0 | – | – | 76 | 3.61 | 0.0443 |
| 3.75–4.00 | 0 | 0 | – | – | 28 | 3.85 | 0.0515 |
| 4.00–∞ | 0 | 0 | – | – | 41 | 4.71 | 0.0529 |

### Continuous vs static at a fixed P99 latency (same engine)

Source: [`bench/results/bench_p99_20261222T223329Z.json`](bench/results/bench_p99_20261222T223329Z.json) · workload `dolly15k`, N=300 per rate, Poisson, B=32, max_new_tokens=128, 3 reps, NVIDIA L4, git `79e7353`. Both policies run the same engine (kernel engine, CUDA graphs, batched prefill); `paged_kernel_static` admits only into an empty engine.

| offered req/s | static tok/s | continuous tok/s | static P99 latency (s) | continuous P99 latency (s) | static ÷ continuous P99 latency | static P99 TTFT (s) | continuous P99 TTFT (s) | latency drift, last third ÷ first third: static / continuous |
|---|---|---|---|---|---|---|---|---|
| 3 | 242.5 ± 3.2 | 246.8 ± 3.6 | 5.02 ± 0.14 | 2.84 ± 0.09 | 1.77× | 2.99 ± 0.09 | 0.10 ± 0.00 | 1.05 / 1.05 |
| 5 | 398.7 ± 7.2 | 404.3 ± 6.5 | 5.44 ± 0.22 | 3.34 ± 0.19 | 1.63× | 3.29 ± 0.18 | 0.12 ± 0.01 | 1.04 / 1.06 |
| 6 | 470.0 ± 4.9 | 482.7 ± 8.6 | 5.54 ± 0.09 | 3.63 ± 0.15 | 1.52× | 3.40 ± 0.19 | 0.12 ± 0.00 | 1.09 / 1.05 |
| 7 | 534.0 ± 16.1 | 558.7 ± 9.2 | 6.09 ± 0.09 | 3.98 ± 0.11 | 1.53× | 3.81 ± 0.08 | 0.16 ± 0.07 | 1.08 / 1.06 |
| 8 | 605.4 ± 3.4 | 632.7 ± 7.4 | 6.42 ± 0.34 | 4.16 ± 0.11 | 1.54× | 3.99 ± 0.35 | 0.23 ± 0.18 | 1.12 / 1.03 |
| 9 | 662.2 ± 17.1 | 707.5 ± 11.9 | 6.79 ± 0.40 | 4.38 ± 0.08 | 1.55× | 4.36 ± 0.34 | 0.49 ± 0.28 | 1.20 / 1.01 |
| 10 | 694.5 ± 22.5 | 777.6 ± 12.7 | 7.84 ± 0.45 | 4.68 ± 0.24 | 1.67× | 5.52 ± 0.54 | 0.87 ± 0.25 | 1.65 / 1.04 |
| 11 | 713.3 ± 5.7 | 844.1 ± 15.5 | 9.36 ± 0.54 | 5.20 ± 0.06 | 1.80× | 7.22 ± 0.47 | 1.26 ± 0.19 | 1.92 / 1.10 |
| 12 | 727.4 ± 25.6 | 887.1 ± 21.7 | 10.68 ± 0.64 | 5.74 ± 0.40 | 1.86× | 8.78 ± 0.40 | 1.88 ± 0.49 | 2.23 / 1.35 |
| 13 | 732.5 ± 18.3 | 908.4 ± 20.2 | 12.12 ± 0.50 | 6.43 ± 0.49 | 1.89× | 9.94 ± 0.36 | 2.79 ± 0.45 | 2.55 / 1.64 |

Where the time goes at 13 req/s (both saturated, B=32 slots): static decodes 17.7 rows per step at 19.4 ms, continuous 26.6 rows at 20.8 ms, so decode alone runs 1.40× faster for continuous (915 vs 1281 tokens per decode-second). Admission and prefill take 7.2 s per run for static (12 admissions) and 8.3 s for continuous (114).

Continuous P99 latency at 3 req/s (the budget unit): 2.84 s.

| budget | static tok/s at budget | continuous tok/s at budget | continuous ÷ static | per rep |
|---|---|---|---|---|
| P99 latency ≤ 1.8× = 5.11 s (added after the run) | 274 | 832 | 3.03× | 2.62, –, 3.40 |
| P99 latency ≤ 1.9× = 5.39 s (added after the run) | 380 | 859 | 2.26× | 2.17, 2.73, 1.87 |
| P99 latency ≤ 2× = 5.67 s (pre-registered) | 486 | 882 | 1.82× | 1.87, 2.29, 1.74 |
| P99 latency ≤ 2.2× = 6.24 s (added after the run) | 566 | 903 | 1.59× | 1.43 †, 1.64, 1.53 |
| P99 latency ≤ 2.5× = 7.09 s (added after the run) | 671 | 908 (top rate) | 1.35× (continuous under budget at every rate) | 1.34 †, 1.36 †, 1.35 † |
| P99 latency ≤ 3× = 8.51 s (pre-registered headline) | 703 | 908 (top rate) | 1.29× (continuous under budget at every rate) | 1.28 †, 1.30 †, 1.31 † |
| P99 latency ≤ 5× = 14.18 s (pre-registered) | 733 (top rate) | 908 (top rate) | 1.24× at the top rate | 1.25 (top rate), 1.24 (top rate), 1.24 (top rate) |
| P99 TTFT ≤ 0.5 s (pre-registered) | never meets it | 709 | – | –, –, – |
| P99 TTFT ≤ 1 s (pre-registered) | never meets it | 799 | – | –, –, – |
| P99 TTFT ≤ 2 s (pre-registered) | never meets it | 890 | – | –, –, – |

† continuous under budget at every rate. Not a lower bound: at its top rates continuous is past its own capacity (mean latency drift 1.35 and 1.64 at 12 and 13 req/s), where a finite run's P99 stays under the budget only because the run ends.

### Kernel engine vs vLLM

vLLM 0.35.0 on NVIDIA L4 (torch 2.14.0+cu130), engine-side torch 2.12.0+cu130. GPU-minutes for the whole job, both containers: 27.4.

| B | engine | engine tok/s | vLLM shipped | vLLM matched | engine ÷ shipped | engine ÷ matched | output tokens: engine / shipped / matched |
|---|---|---|---|---|---|---|---|
| 32 | paged_kernel_graphs_packed_gqa_rule | 1342.3 ± 3.8 | 1732.9 ± 25.1 | 1721.9 ± 20.4 | 77% | 78% | 83,994 / 83,810 / 83,746 |
| 32 | paged_kernel_graphs_packed_gqa_rule_mixed | 1464.6 ± 5.1 | 1732.9 ± 25.1 | 1721.9 ± 20.4 | 85% | 85% | 84,600 / 83,810 / 83,746 |
| 128 | paged_kernel_graphs_packed_gqa_rule | 3180.3 ± 20.4 | 3544.6 ± 39.5 | 3568.8 ± 29.1 | 90% | 89% | 83,765 / 83,775 / 83,440 |
| 128 | paged_kernel_graphs_packed_gqa_rule_mixed | 3596.5 ± 20.8 | 3544.6 ± 39.5 | 3568.8 ± 29.1 | 101% | 101% | 83,869 / 83,775 / 83,440 |

| B | side | run (s) | of which admission + prefill (s) | engine steps | ms per step | TPOT p50 (ms) | prefill-only pass (s) | prompt tokens served from prefix cache |
|---|---|---|---|---|---|---|---|---|
| 32 | paged_kernel_graphs_packed_gqa_rule | 62.6 | 12.6 | 2,760 | 22.7 | 22.1 | 9.7 | 0 |
| 32 | paged_kernel_graphs_packed_gqa_rule_mixed | 57.8 | 0.7 | 2,853 | 20.2 | 20.1 | 13.1 | 0 |
| 32 | vllm_shipped | 48.4 | mixed into steps | 2,715 | 17.8 | 17.5 | 7.3 | 0 |
| 32 | vllm_matched | 48.6 | mixed into steps | 2,713 | 17.9 | 17.6 | 7.3 | 0 |
| 128 | paged_kernel_graphs_packed_gqa_rule | 26.3 | 9.6 | 729 | 36.1 | 35.2 | 9.4 | 0 |
| 128 | paged_kernel_graphs_packed_gqa_rule_mixed | 23.3 | 0.6 | 787 | 29.6 | 30.9 | 13.0 | 0 |
| 128 | vllm_shipped | 23.6 | mixed into steps | 734 | 32.2 | 32.2 | 7.2 | 0 |
| 128 | vllm_matched | 23.4 | mixed into steps | 733 | 31.9 | 32.3 | 7.2 | 0 |

Gap split, assuming vLLM's in-run prefill costs what its prefill-only pass does (unmeasured; the error could go either way): B=32, paged_kernel_graphs_packed_gqa_rule: gap 14.2 s = prefill 5.3 s (37%) + decode 8.9 s (63%); B=32, paged_kernel_graphs_packed_gqa_rule_mixed: gap 9.4 s (prefill rides decode steps, not separable); B=32: vLLM decode ≈ 15.1 ms per step; B=128, paged_kernel_graphs_packed_gqa_rule: gap 2.7 s = prefill 2.4 s (90%) + decode 0.3 s (10%); B=128, paged_kernel_graphs_packed_gqa_rule_mixed: gap -0.3 s (prefill rides decode steps, not separable); B=128: vLLM decode ≈ 22.5 ms per step.

Prefill cost per token (rep 0; tokens run are the engine's logged counts, or its admission rule replayed over the requests each step admitted in files without them):

| B | pass | side | admissions | forwards | prefill tokens | × real | prefill s | µs per prefill token |
|---|---|---|---|---|---|---|---|---|
| 32 | run | paged_kernel_graphs_packed_gqa_rule (logged) | 217 | 218 | 110,213 | 1.00 | 12.5 | 114 |
| 32 | run | paged_kernel_graphs_packed_gqa_rule_mixed (rides decode steps) | – | 531 steps | 110,213 | 1.00 | – | – |
| 32 | prefill-only | paged_kernel_graphs_packed_gqa_rule (logged) | 32 | 72 | 110,213 | 1.00 | 9.7 | 88 |
| 32 | prefill-only | paged_kernel_graphs_packed_gqa_rule_mixed (rides decode steps) | – | 431 steps | 110,213 | 1.00 | 13.1 | 119 |
| 32 | prefill-only | vllm_shipped (unpadded) | – | – | 110,213 | 1.00 | 7.3 | 66 |
| 128 | run | paged_kernel_graphs_packed_gqa_rule (logged) | 86 | 99 | 110,213 | 1.00 | 9.7 | 88 |
| 128 | run | paged_kernel_graphs_packed_gqa_rule_mixed (rides decode steps) | – | 467 steps | 110,213 | 1.00 | – | – |
| 128 | prefill-only | paged_kernel_graphs_packed_gqa_rule (logged) | 8 | 61 | 110,213 | 1.00 | 9.4 | 86 |
| 128 | prefill-only | paged_kernel_graphs_packed_gqa_rule_mixed (rides decode steps) | – | 431 steps | 110,213 | 1.00 | 13.0 | 118 |
| 128 | prefill-only | vllm_shipped (unpadded) | – | – | 110,213 | 1.00 | 7.2 | 65 |

Cost of one prefill forward by tokens run (every in-run rep), from the engine's prefill log:

| B | engine | tokens run per forward | forwards | median ms per forward | median µs per token run |
|---|---|---|---|---|---|
| 32 | paged_kernel_graphs_packed_gqa_rule | 1–256 | 168 | 46.9 | 250 |
| 32 | paged_kernel_graphs_packed_gqa_rule | 257–512 | 231 | 47.2 | 135 |
| 32 | paged_kernel_graphs_packed_gqa_rule | 513–1024 | 204 | 52.8 | 79 |
| 32 | paged_kernel_graphs_packed_gqa_rule | 1025–2048 | 51 | 100.4 | 80 |
| 128 | paged_kernel_graphs_packed_gqa_rule | 257–512 | 27 | 47.6 | 111 |
| 128 | paged_kernel_graphs_packed_gqa_rule | 513–1024 | 126 | 64.4 | 78 |
| 128 | paged_kernel_graphs_packed_gqa_rule | 1025–2048 | 144 | 120.8 | 81 |

vLLM settings (requested, then as vLLM resolved them):

- `vllm_shipped_B32`: `{"model": "Qwen/Qwen2.5-1.5B-Instruct", "dtype": "bfloat16", "max_num_seqs": 32, "seed": 0}` → `{"max_num_batched_tokens": 8192, "enable_chunked_prefill": true, "enable_prefix_caching": true, "block_size": 64, "num_gpu_blocks": 9824, "gpu_memory_utilization": null, "cudagraph_mode": "FULL_AND_PIECEWISE", "compilation_mode": "3", "max_model_len": 32768}`, sampling `{"temperature": 0.0, "logprobs": 0, "detokenize": false}`
- `vllm_shipped_B128`: `{"model": "Qwen/Qwen2.5-1.5B-Instruct", "dtype": "bfloat16", "max_num_seqs": 128, "seed": 0}` → `{"max_num_batched_tokens": 8192, "enable_chunked_prefill": true, "enable_prefix_caching": true, "block_size": 64, "num_gpu_blocks": 9696, "gpu_memory_utilization": null, "cudagraph_mode": "FULL_AND_PIECEWISE", "compilation_mode": "3", "max_model_len": 32768}`, sampling `{"temperature": 0.0, "logprobs": 0, "detokenize": false}`
- `vllm_matched_B32`: `{"model": "Qwen/Qwen2.5-1.5B-Instruct", "dtype": "bfloat16", "max_num_seqs": 32, "seed": 0, "enable_prefix_caching": false, "block_size": 16, "num_gpu_blocks_override": 2248, "max_model_len": 2048}` → `{"max_num_batched_tokens": 8192, "enable_chunked_prefill": true, "enable_prefix_caching": false, "block_size": 16, "num_gpu_blocks": 2248, "gpu_memory_utilization": null, "cudagraph_mode": "FULL_AND_PIECEWISE", "compilation_mode": "3", "max_model_len": 2048}`, sampling `{"temperature": 0.0, "logprobs": 0, "detokenize": false}`
- `vllm_matched_B128`: `{"model": "Qwen/Qwen2.5-1.5B-Instruct", "dtype": "bfloat16", "max_num_seqs": 128, "seed": 0, "enable_prefix_caching": false, "block_size": 16, "num_gpu_blocks_override": 8968, "max_model_len": 2048}` → `{"max_num_batched_tokens": 8192, "enable_chunked_prefill": true, "enable_prefix_caching": false, "block_size": 16, "num_gpu_blocks": 8968, "gpu_memory_utilization": null, "cudagraph_mode": "FULL_AND_PIECEWISE", "compilation_mode": "3", "max_model_len": 2048}`, sampling `{"temperature": 0.0, "logprobs": 0, "detokenize": false}`

Every run of both sides, including the prefill-only passes (max_new_tokens=1). Peak MB is not comparable across sides: the engine's is torch.cuda.max_memory_allocated(), vLLM's is the driver's device-wide usage after the pass (its model runs in another process).

Source: [`bench/results/bench_vllm_20261230T201758Z.json`](bench/results/bench_vllm_20261230T201758Z.json) · workload `dolly15k`, N=1000, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `0e888d8`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1342.3 ± 3.8 | 15.98 ± 0.04 | 30.87 ± 0.13 | 56.11 ± 0.17 | 61.97 ± 0.17 | 62.58 ± 0.17 | 28.97 ± 0.13 | 60.00 ± 0.18 | 4640 ± 0 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 1464.6 ± 5.1 | 17.31 ± 0.06 | 28.27 ± 0.04 | 51.60 ± 0.16 | 57.11 ± 0.20 | 57.77 ± 0.20 | 26.46 ± 0.04 | 55.15 ± 0.19 | 4718 ± 0 |
| vllm_shipped | 1732.9 ± 25.1 | 20.68 ± 0.30 | 24.16 ± 0.54 | 43.32 ± 0.67 | 47.86 ± 0.70 | 48.37 ± 0.70 | 22.83 ± 0.53 | 46.18 ± 0.69 | 22447 ± 0 |
| vllm_matched | 1721.9 ± 20.4 | 20.56 ± 0.26 | 24.14 ± 0.63 | 43.50 ± 0.63 | 48.09 ± 0.59 | 48.64 ± 0.61 | 22.82 ± 0.61 | 46.34 ± 0.59 | 5432 ± 34 |

Source: [`bench/results/bench_vllm_20261230T201758Z.json`](bench/results/bench_vllm_20261230T201758Z.json) · workload `dolly15k`, N=1000, B=32, max_new_tokens=1, 1 reps, bfloat16, greedy, NVIDIA L4, git `0e888d8`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 103.3 | 103.30 | 4.73 | 8.80 | 9.54 | 9.68 | 4.73 | 9.54 | 4534 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 76.2 | 76.17 | 6.23 | 11.38 | 12.92 | 13.13 | 6.23 | 12.92 | 4585 |
| vllm_shipped | 136.8 | 136.79 | 3.74 | 6.66 | 7.20 | 7.31 | 3.74 | 7.20 | 23125 |
| vllm_matched | 136.4 | 136.40 | 3.78 | 6.38 | 7.31 | 7.33 | 3.78 | 7.31 | 6236 |

Source: [`bench/results/bench_vllm_20261230T201758Z.json`](bench/results/bench_vllm_20261230T201758Z.json) · workload `dolly15k`, N=1000, B=128, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `0e888d8`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 3180.3 ± 20.4 | 37.97 ± 0.24 | 13.77 ± 0.05 | 24.29 ± 0.14 | 26.22 ± 0.17 | 26.34 ± 0.17 | 10.89 ± 0.03 | 23.41 ± 0.13 | 8019 ± 0 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 3596.5 ± 20.8 | 42.88 ± 0.25 | 12.11 ± 0.08 | 21.17 ± 0.13 | 23.11 ± 0.13 | 23.32 ± 0.14 | 9.77 ± 0.06 | 20.43 ± 0.12 | 9617 ± 0 |
| vllm_shipped | 3544.6 ± 39.5 | 42.31 ± 0.76 | 12.66 ± 0.45 | 21.84 ± 0.44 | 23.44 ± 0.48 | 23.64 ± 0.43 | 10.06 ± 0.47 | 21.17 ± 0.44 | 22751 ± 0 |
| vllm_matched | 3568.8 ± 29.1 | 42.77 ± 0.35 | 12.32 ± 0.29 | 21.57 ± 0.19 | 23.15 ± 0.19 | 23.38 ± 0.19 | 9.72 ± 0.29 | 20.90 ± 0.20 | 9109 ± 0 |

Source: [`bench/results/bench_vllm_20261230T201758Z.json`](bench/results/bench_vllm_20261230T201758Z.json) · workload `dolly15k`, N=1000, B=128, max_new_tokens=1, 1 reps, bfloat16, greedy, NVIDIA L4, git `0e888d8`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 105.9 | 105.91 | 4.60 | 9.44 | 9.44 | 9.44 | 4.60 | 9.44 | 7549 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 77.2 | 77.20 | 6.17 | 11.25 | 12.75 | 12.95 | 6.17 | 12.75 | 9072 |
| vllm_shipped | 139.7 | 139.72 | 3.70 | 6.73 | 7.16 | 7.16 | 3.70 | 7.16 | 22751 |
| vllm_matched | 139.5 | 139.48 | 3.69 | 6.74 | 7.17 | 7.17 | 3.69 | 7.17 | 9109 |


### Whole prompts riding on decode steps (stage 3a)

Source: [`bench/results/bench_mixed_20261229T020640Z.json`](bench/results/bench_mixed_20261229T020640Z.json) · workload `dolly15k`, N=1000, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `5e4ad32`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1345.2 ± 2.1 | 16.02 ± 0.03 | 30.79 ± 0.12 | 55.97 ± 0.09 | 61.84 ± 0.10 | 62.44 ± 0.10 | 28.90 ± 0.13 | 59.86 ± 0.10 | 4640 ± 0 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 1412.3 ± 2.6 | 16.68 ± 0.03 | 29.43 ± 0.08 | 53.66 ± 0.09 | 59.47 ± 0.11 | 59.96 ± 0.11 | 27.71 ± 0.08 | 57.56 ± 0.10 | 4886 ± 0 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 1443.3 ± 3.0 | 17.14 ± 0.04 | 28.54 ± 0.10 | 52.28 ± 0.15 | 57.77 ± 0.12 | 58.34 ± 0.12 | 26.86 ± 0.08 | 55.66 ± 0.13 | 4886 ± 0 |

Source: [`bench/results/bench_mixed_20261229T020640Z.json`](bench/results/bench_mixed_20261229T020640Z.json) · workload `dolly15k`, N=1000, B=128, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `5e4ad32`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 3190.3 ± 24.9 | 38.09 ± 0.30 | 13.74 ± 0.12 | 24.21 ± 0.18 | 26.14 ± 0.20 | 26.26 ± 0.21 | 10.87 ± 0.10 | 23.33 ± 0.18 | 8019 ± 0 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 3293.4 ± 4.0 | 39.20 ± 0.05 | 13.26 ± 0.02 | 23.31 ± 0.02 | 25.33 ± 0.03 | 25.51 ± 0.03 | 10.51 ± 0.02 | 22.57 ± 0.01 | 9733 ± 0 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 3244.2 ± 13.7 | 38.35 ± 0.16 | 13.62 ± 0.08 | 24.00 ± 0.10 | 25.88 ± 0.11 | 26.08 ± 0.11 | 10.83 ± 0.08 | 23.16 ± 0.10 | 9733 ± 0 |

Source: [`bench/results/bench_mixed_20261229T020640Z.json`](bench/results/bench_mixed_20261229T020640Z.json) · workload `dolly15k`, N=300, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `5e4ad32`


**Offered load 4.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 328.0 ± 3.8 | 3.86 ± 0.05 | 1.89 ± 0.03 | 2.57 ± 0.04 | 2.81 ± 0.10 | 2.88 ± 0.09 | 0.05 ± 0.00 | 0.10 ± 0.00 | 4444 ± 4 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 327.1 ± 4.6 | 3.87 ± 0.05 | 1.65 ± 0.03 | 2.21 ± 0.01 | 2.33 ± 0.00 | 2.38 ± 0.02 | 0.03 ± 0.00 | 0.08 ± 0.00 | 4687 ± 0 |

**Offered load 8.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 632.9 ± 7.1 | 7.50 ± 0.09 | 2.27 ± 0.02 | 3.26 ± 0.10 | 3.66 ± 0.06 | 3.70 ± 0.06 | 0.06 ± 0.00 | 0.14 ± 0.06 | 4445 ± 4 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 634.1 ± 8.9 | 7.53 ± 0.10 | 1.77 ± 0.03 | 2.45 ± 0.02 | 2.59 ± 0.03 | 2.61 ± 0.04 | 0.03 ± 0.00 | 0.09 ± 0.00 | 4687 ± 0 |

**Offered load 12.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 929.9 ± 12.6 | 10.94 ± 0.15 | 2.63 ± 0.07 | 3.71 ± 0.13 | 4.01 ± 0.15 | 4.16 ± 0.22 | 0.07 ± 0.01 | 0.68 ± 0.27 | 4463 ± 22 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 927.8 ± 13.6 | 10.98 ± 0.15 | 1.99 ± 0.04 | 2.72 ± 0.04 | 2.84 ± 0.03 | 2.88 ± 0.06 | 0.03 ± 0.00 | 0.19 ± 0.18 | 4688 ± 2 |

**Offered load 14.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1066.1 ± 15.6 | 12.55 ± 0.20 | 2.64 ± 0.11 | 3.73 ± 0.02 | 4.13 ± 0.02 | 4.36 ± 0.16 | 0.22 ± 0.09 | 1.00 ± 0.18 | 4482 ± 11 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 1067.6 ± 19.0 | 12.64 ± 0.18 | 2.06 ± 0.05 | 2.82 ± 0.04 | 3.08 ± 0.28 | 3.19 ± 0.28 | 0.04 ± 0.00 | 0.42 ± 0.26 | 4688 ± 2 |

**Offered load 16.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1149.4 ± 38.4 | 13.62 ± 0.42 | 3.09 ± 0.30 | 4.10 ± 0.36 | 4.58 ± 0.46 | 4.72 ± 0.42 | 0.86 ± 0.32 | 1.77 ± 0.40 | 4483 ± 14 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 1208.9 ± 16.4 | 14.21 ± 0.20 | 2.34 ± 0.14 | 3.22 ± 0.29 | 3.73 ± 0.30 | 3.82 ± 0.26 | 0.15 ± 0.16 | 0.94 ± 0.22 | 4687 ± 0 |

Source: [`bench/results/bench_mixed_20261229T020640Z.json`](bench/results/bench_mixed_20261229T020640Z.json) · workload `dolly15k`, N=300, B=128, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `5e4ad32`


**Offered load 10.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 783.4 ± 10.2 | 9.25 ± 0.13 | 2.55 ± 0.05 | 3.78 ± 0.09 | 4.24 ± 0.04 | 4.33 ± 0.12 | 0.06 ± 0.00 | 0.11 ± 0.00 | 7672 ± 4 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 778.1 ± 10.1 | 9.28 ± 0.13 | 1.85 ± 0.02 | 2.63 ± 0.04 | 2.75 ± 0.07 | 2.78 ± 0.06 | 0.03 ± 0.00 | 0.09 ± 0.00 | 9386 ± 0 |

**Offered load 20.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1442.2 ± 16.2 | 17.08 ± 0.26 | 3.37 ± 0.19 | 6.14 ± 0.37 | 6.32 ± 0.41 | 6.36 ± 0.38 | 0.07 ± 0.01 | 0.15 ± 0.02 | 7698 ± 18 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 1468.1 ± 21.9 | 17.28 ± 0.24 | 2.31 ± 0.02 | 3.33 ± 0.08 | 3.48 ± 0.11 | 3.52 ± 0.13 | 0.04 ± 0.00 | 0.12 ± 0.01 | 9387 ± 2 |

**Offered load 30.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1997.1 ± 20.1 | 23.68 ± 0.34 | 3.52 ± 0.10 | 6.32 ± 0.22 | 6.68 ± 0.19 | 6.75 ± 0.18 | 0.10 ± 0.01 | 0.56 ± 0.04 | 7738 ± 25 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 2027.3 ± 29.1 | 23.99 ± 0.36 | 2.61 ± 0.07 | 4.18 ± 0.18 | 4.37 ± 0.23 | 4.41 ± 0.25 | 0.05 ± 0.01 | 0.18 ± 0.05 | 9386 ± 3 |

**Offered load 36.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 2243.8 ± 57.4 | 26.51 ± 0.77 | 3.57 ± 0.15 | 5.86 ± 0.16 | 6.37 ± 0.20 | 6.46 ± 0.21 | 0.13 ± 0.01 | 0.98 ± 0.23 | 7764 ± 7 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 2318.5 ± 40.1 | 27.42 ± 0.43 | 2.77 ± 0.05 | 4.58 ± 0.05 | 4.85 ± 0.03 | 4.87 ± 0.03 | 0.06 ± 0.01 | 0.27 ± 0.12 | 9410 ± 0 |

**Offered load 40.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 2332.5 ± 86.3 | 27.75 ± 0.96 | 3.63 ± 0.15 | 5.62 ± 0.19 | 6.16 ± 0.26 | 6.22 ± 0.29 | 0.16 ± 0.04 | 1.15 ± 0.21 | 7752 ± 19 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 2451.3 ± 70.6 | 29.04 ± 0.75 | 3.05 ± 0.13 | 4.70 ± 0.04 | 4.97 ± 0.03 | 5.00 ± 0.02 | 0.09 ± 0.02 | 0.52 ± 0.17 | 9411 ± 0 |

B=32, closed loop, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 5.0 ± 0.3% · P99 TPOT 26.1 ± 0.0 vs 25.4 ± 0.1 ms · P99 TTFT 57.56 ± 0.10 vs 59.86 ± 0.10 s  
B=32, closed loop, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 7.3 ± 0.1% · P99 TPOT 28.0 ± 0.1 vs 25.4 ± 0.1 ms · P99 TTFT 55.66 ± 0.13 vs 59.86 ± 0.10 s  
B=128, closed loop, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 3.2 ± 0.9% · P99 TPOT 45.8 ± 0.2 vs 44.5 ± 0.2 ms · P99 TTFT 22.57 ± 0.01 vs 23.33 ± 0.18 s  
B=128, closed loop, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 1.7 ± 1.2% · P99 TPOT 46.7 ± 0.3 vs 44.5 ± 0.2 ms · P99 TTFT 23.16 ± 0.10 vs 23.33 ± 0.18 s  
B=32, 4.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -0.3 ± 0.4% · P99 TPOT 20.1 ± 0.7 vs 25.1 ± 1.6 ms · P99 TTFT 0.08 ± 0.00 vs 0.10 ± 0.00 s  
B=32, 8.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 0.2 ± 0.7% · P99 TPOT 23.3 ± 1.6 vs 35.0 ± 1.6 ms · P99 TTFT 0.09 ± 0.00 vs 0.14 ± 0.06 s  
B=32, 12.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -0.2 ± 0.1% · P99 TPOT 26.3 ± 0.5 vs 35.6 ± 1.0 ms · P99 TTFT 0.19 ± 0.18 vs 0.68 ± 0.27 s  
B=32, 14.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 0.1 ± 0.4% · P99 TPOT 27.7 ± 1.0 vs 35.4 ± 2.8 ms · P99 TTFT 0.42 ± 0.26 vs 1.00 ± 0.18 s  
B=32, 16.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 5.2 ± 2.4% · P99 TPOT 26.5 ± 0.5 vs 34.5 ± 0.4 ms · P99 TTFT 0.94 ± 0.22 vs 1.77 ± 0.40 s  
B=128, 10.0 req/s, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -0.7 ± 0.3% · P99 TPOT 24.7 ± 0.8 vs 40.7 ± 4.2 ms · P99 TTFT 0.09 ± 0.00 vs 0.11 ± 0.00 s  
B=128, 20.0 req/s, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 1.8 ± 0.4% · P99 TPOT 33.0 ± 1.1 vs 58.7 ± 2.4 ms · P99 TTFT 0.12 ± 0.01 vs 0.15 ± 0.02 s  
B=128, 30.0 req/s, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 1.5 ± 0.5% · P99 TPOT 41.5 ± 3.4 vs 66.2 ± 3.4 ms · P99 TTFT 0.18 ± 0.05 vs 0.56 ± 0.04 s  
B=128, 36.0 req/s, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 3.3 ± 1.1% · P99 TPOT 45.7 ± 2.0 vs 68.8 ± 1.0 ms · P99 TTFT 0.27 ± 0.12 vs 0.98 ± 0.23 s  
B=128, 40.0 req/s, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 5.1 ± 1.1% · P99 TPOT 48.3 ± 3.2 vs 70.7 ± 6.4 ms · P99 TTFT 0.52 ± 0.17 vs 1.15 ± 0.21 s  


### Prompts split across decode steps through K6 (stage 3b)

Source: [`bench/results/bench_split_20261229T233634Z.json`](bench/results/bench_split_20261229T233634Z.json) · workload `dolly15k`, N=1000, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `a34c35a`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1321.7 ± 7.8 | 15.74 ± 0.09 | 31.35 ± 0.23 | 57.01 ± 0.36 | 62.94 ± 0.37 | 63.55 ± 0.37 | 29.43 ± 0.21 | 60.94 ± 0.37 | 4640 ± 0 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 1437.6 ± 2.7 | 16.99 ± 0.03 | 28.83 ± 0.03 | 52.59 ± 0.09 | 58.19 ± 0.11 | 58.85 ± 0.11 | 26.98 ± 0.03 | 56.20 ± 0.10 | 4718 ± 0 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 1480.8 ± 5.8 | 17.61 ± 0.07 | 27.95 ± 0.19 | 50.77 ± 0.20 | 56.25 ± 0.22 | 56.78 ± 0.22 | 26.24 ± 0.19 | 54.18 ± 0.21 | 4718 ± 0 |

Source: [`bench/results/bench_split_20261229T233634Z.json`](bench/results/bench_split_20261229T233634Z.json) · workload `dolly15k`, N=1000, B=128, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `a34c35a`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 3153.3 ± 28.8 | 37.64 ± 0.34 | 13.87 ± 0.11 | 24.50 ± 0.23 | 26.45 ± 0.24 | 26.57 ± 0.24 | 10.99 ± 0.10 | 23.62 ± 0.22 | 8019 ± 0 |
| paged_kernel_graphs_packed_gqa_rule_mixed | 3533.3 ± 8.2 | 42.13 ± 0.10 | 12.33 ± 0.03 | 21.56 ± 0.05 | 23.52 ± 0.05 | 23.74 ± 0.06 | 9.95 ± 0.03 | 20.81 ± 0.05 | 9617 ± 0 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 3499.3 ± 19.8 | 41.79 ± 0.24 | 12.55 ± 0.08 | 21.79 ± 0.13 | 23.68 ± 0.13 | 23.93 ± 0.13 | 9.97 ± 0.07 | 21.03 ± 0.13 | 9617 ± 0 |
| paged_kernel_graphs_packed_gqa_mixed_m1_b128 | 3042.0 ± 17.8 | 36.11 ± 0.21 | 14.19 ± 0.09 | 24.81 ± 0.14 | 27.36 ± 0.16 | 27.69 ± 0.16 | 11.85 ± 0.07 | 24.86 ± 0.14 | 9187 ± 0 |
| paged_kernel_graphs_packed_gqa_mixed_m1_b512 | 3277.2 ± 5.9 | 38.97 ± 0.07 | 13.36 ± 0.00 | 23.53 ± 0.04 | 25.42 ± 0.05 | 25.66 ± 0.05 | 10.51 ± 0.01 | 22.72 ± 0.03 | 10046 ± 0 |

Source: [`bench/results/bench_split_20261229T233634Z.json`](bench/results/bench_split_20261229T233634Z.json) · workload `dolly15k`, N=300, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `a34c35a`


**Offered load 4.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 327.4 ± 4.1 | 3.86 ± 0.05 | 1.98 ± 0.05 | 2.70 ± 0.12 | 2.97 ± 0.23 | 3.08 ± 0.27 | 0.06 ± 0.01 | 0.11 ± 0.01 | 4444 ± 4 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 325.1 ± 4.4 | 3.86 ± 0.05 | 1.64 ± 0.01 | 2.23 ± 0.02 | 2.34 ± 0.02 | 2.42 ± 0.04 | 0.03 ± 0.00 | 0.11 ± 0.00 | 4609 ± 0 |

**Offered load 8.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 633.7 ± 9.3 | 7.51 ± 0.11 | 2.37 ± 0.05 | 3.38 ± 0.09 | 3.75 ± 0.09 | 3.81 ± 0.12 | 0.06 ± 0.00 | 0.13 ± 0.05 | 4446 ± 4 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 629.4 ± 9.9 | 7.52 ± 0.10 | 1.70 ± 0.01 | 2.42 ± 0.01 | 2.54 ± 0.04 | 2.56 ± 0.02 | 0.03 ± 0.00 | 0.11 ± 0.01 | 4613 ± 1 |

**Offered load 12.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 924.4 ± 15.3 | 10.93 ± 0.15 | 2.64 ± 0.10 | 3.80 ± 0.16 | 4.11 ± 0.16 | 4.20 ± 0.17 | 0.08 ± 0.01 | 0.76 ± 0.25 | 4463 ± 5 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 921.4 ± 14.7 | 10.98 ± 0.15 | 1.88 ± 0.03 | 2.65 ± 0.04 | 2.74 ± 0.03 | 2.81 ± 0.05 | 0.04 ± 0.00 | 0.18 ± 0.11 | 4618 ± 1 |

**Offered load 14.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1060.4 ± 20.4 | 12.51 ± 0.23 | 2.73 ± 0.12 | 3.83 ± 0.05 | 4.20 ± 0.08 | 4.33 ± 0.04 | 0.25 ± 0.12 | 1.09 ± 0.20 | 4489 ± 1 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 1056.7 ± 15.8 | 12.63 ± 0.17 | 1.92 ± 0.08 | 2.72 ± 0.01 | 2.90 ± 0.16 | 2.95 ± 0.16 | 0.04 ± 0.00 | 0.34 ± 0.20 | 4619 ± 0 |

**Offered load 16.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1147.6 ± 29.7 | 13.55 ± 0.39 | 3.12 ± 0.21 | 4.13 ± 0.27 | 4.65 ± 0.44 | 4.74 ± 0.39 | 0.85 ± 0.24 | 1.74 ± 0.38 | 4475 ± 5 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 1196.4 ± 17.3 | 14.24 ± 0.19 | 2.08 ± 0.07 | 2.87 ± 0.14 | 3.26 ± 0.23 | 3.36 ± 0.18 | 0.05 ± 0.02 | 0.65 ± 0.20 | 4619 ± 0 |

Source: [`bench/results/bench_split_20261229T233634Z.json`](bench/results/bench_split_20261229T233634Z.json) · workload `dolly15k`, N=300, B=128, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `a34c35a`


**Offered load 10.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 782.0 ± 13.8 | 9.24 ± 0.13 | 2.53 ± 0.03 | 3.71 ± 0.05 | 4.12 ± 0.15 | 4.25 ± 0.14 | 0.06 ± 0.00 | 0.11 ± 0.00 | 7675 ± 7 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 779.6 ± 12.6 | 9.28 ± 0.13 | 1.78 ± 0.03 | 2.54 ± 0.02 | 2.65 ± 0.04 | 2.69 ± 0.04 | 0.03 ± 0.00 | 0.12 ± 0.01 | 9316 ± 3 |

**Offered load 20.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 1441.4 ± 18.3 | 17.04 ± 0.24 | 3.33 ± 0.09 | 5.93 ± 0.20 | 6.09 ± 0.20 | 6.13 ± 0.21 | 0.07 ± 0.00 | 0.13 ± 0.00 | 7682 ± 1 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 1459.6 ± 19.6 | 17.30 ± 0.25 | 2.18 ± 0.07 | 3.04 ± 0.06 | 3.15 ± 0.09 | 3.16 ± 0.09 | 0.04 ± 0.00 | 0.14 ± 0.01 | 9333 ± 1 |

**Offered load 30.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 2003.7 ± 28.2 | 23.62 ± 0.33 | 3.54 ± 0.09 | 6.32 ± 0.21 | 6.68 ± 0.16 | 6.72 ± 0.17 | 0.10 ± 0.00 | 0.54 ± 0.04 | 7738 ± 25 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 2017.1 ± 23.0 | 24.08 ± 0.34 | 2.41 ± 0.04 | 3.53 ± 0.11 | 3.64 ± 0.09 | 3.66 ± 0.08 | 0.05 ± 0.00 | 0.17 ± 0.00 | 9352 ± 4 |

**Offered load 40.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 2318.0 ± 90.7 | 27.47 ± 0.96 | 3.71 ± 0.14 | 5.73 ± 0.16 | 6.19 ± 0.24 | 6.26 ± 0.27 | 0.16 ± 0.02 | 1.23 ± 0.21 | 7754 ± 9 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 2501.9 ± 45.3 | 29.67 ± 0.47 | 2.64 ± 0.02 | 4.05 ± 0.10 | 4.23 ± 0.03 | 4.28 ± 0.05 | 0.07 ± 0.01 | 0.23 ± 0.01 | 9374 ± 4 |

Source: [`bench/results/bench_split_20261229T233634Z.json`](bench/results/bench_split_20261229T233634Z.json) · workload `dolly15k`, N=300, B=128, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `a34c35a`


**Offered load 36.0 req/s** (Poisson)

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| paged_kernel_graphs_packed_gqa_rule | 2236.5 ± 63.9 | 26.57 ± 0.84 | 3.47 ± 0.14 | 5.85 ± 0.13 | 6.33 ± 0.21 | 6.38 ± 0.21 | 0.12 ± 0.00 | 0.91 ± 0.22 | 7750 ± 21 |
| paged_kernel_graphs_packed_gqa_mixed_m1 | 2323.8 ± 30.2 | 27.57 ± 0.41 | 2.57 ± 0.02 | 3.85 ± 0.02 | 3.99 ± 0.06 | 4.03 ± 0.06 | 0.05 ± 0.01 | 0.20 ± 0.01 | 9363 ± 5 |
| paged_kernel_graphs_packed_gqa_mixed_m1_b128 | 2257.0 ± 44.6 | 26.56 ± 0.51 | 2.94 ± 0.05 | 3.99 ± 0.09 | 4.15 ± 0.16 | 4.22 ± 0.14 | 0.33 ± 0.08 | 0.85 ± 0.14 | 8927 ± 1 |
| paged_kernel_graphs_packed_gqa_mixed_m1_b512 | 2322.4 ± 36.6 | 27.51 ± 0.39 | 2.67 ± 0.01 | 4.31 ± 0.14 | 4.54 ± 0.11 | 4.57 ± 0.12 | 0.05 ± 0.00 | 0.16 ± 0.02 | 9801 ± 6 |

B=32, closed loop, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 8.8 ± 0.8% · P99 TPOT 24.0 ± 0.1 vs 25.9 ± 0.1 ms · P99 TTFT 56.20 ± 0.10 vs 60.94 ± 0.37 s  
B=32, closed loop, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 12.0 ± 1.0% · P99 TPOT 24.6 ± 0.1 vs 25.9 ± 0.1 ms · P99 TTFT 54.18 ± 0.21 vs 60.94 ± 0.37 s  
B=128, closed loop, `paged_kernel_graphs_packed_gqa_rule_mixed` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 12.1 ± 1.3% · P99 TPOT 35.7 ± 0.2 vs 45.5 ± 0.9 ms · P99 TTFT 20.81 ± 0.05 vs 23.62 ± 0.22 s  
B=128, closed loop, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 11.0 ± 1.6% · P99 TPOT 37.5 ± 0.3 vs 45.5 ± 0.9 ms · P99 TTFT 21.03 ± 0.13 vs 23.62 ± 0.22 s  
B=128, closed loop, `paged_kernel_graphs_packed_gqa_mixed_m1_b128` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -3.5 ± 1.3% · P99 TPOT 30.1 ± 0.2 vs 45.5 ± 0.9 ms · P99 TTFT 24.86 ± 0.14 vs 23.62 ± 0.22 s  
B=128, closed loop, `paged_kernel_graphs_packed_gqa_mixed_m1_b512` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 3.9 ± 1.1% · P99 TPOT 52.3 ± 0.3 vs 45.5 ± 0.9 ms · P99 TTFT 22.72 ± 0.03 vs 23.62 ± 0.22 s  
B=32, 4.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -0.7 ± 0.6% · P99 TPOT 19.0 ± 0.4 vs 27.2 ± 2.4 ms · P99 TTFT 0.11 ± 0.00 vs 0.11 ± 0.01 s  
B=32, 8.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -0.7 ± 0.7% · P99 TPOT 21.1 ± 0.3 vs 35.5 ± 0.5 ms · P99 TTFT 0.11 ± 0.01 vs 0.13 ± 0.05 s  
B=32, 12.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -0.3 ± 0.3% · P99 TPOT 23.3 ± 0.5 vs 37.6 ± 1.3 ms · P99 TTFT 0.18 ± 0.11 vs 0.76 ± 0.25 s  
B=32, 14.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -0.3 ± 1.4% · P99 TPOT 23.8 ± 0.4 vs 35.7 ± 1.8 ms · P99 TTFT 0.34 ± 0.20 vs 1.09 ± 0.20 s  
B=32, 16.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 4.3 ± 1.6% · P99 TPOT 23.9 ± 0.4 vs 34.3 ± 1.4 ms · P99 TTFT 0.65 ± 0.20 vs 1.74 ± 0.38 s  
B=128, 10.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s -0.3 ± 0.2% · P99 TPOT 22.4 ± 0.0 vs 39.4 ± 3.6 ms · P99 TTFT 0.12 ± 0.01 vs 0.11 ± 0.00 s  
B=128, 20.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 1.3 ± 0.5% · P99 TPOT 27.2 ± 0.7 vs 56.4 ± 1.1 ms · P99 TTFT 0.14 ± 0.01 vs 0.13 ± 0.00 s  
B=128, 30.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 0.7 ± 0.3% · P99 TPOT 31.1 ± 0.5 vs 64.5 ± 1.8 ms · P99 TTFT 0.17 ± 0.00 vs 0.54 ± 0.04 s  
B=128, 40.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 8.0 ± 2.5% · P99 TPOT 35.6 ± 0.7 vs 72.6 ± 5.2 ms · P99 TTFT 0.23 ± 0.01 vs 1.23 ± 0.21 s  
B=128, 36.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 3.9 ± 1.7% · P99 TPOT 33.9 ± 0.6 vs 67.8 ± 4.8 ms · P99 TTFT 0.20 ± 0.01 vs 0.91 ± 0.22 s  
B=128, 36.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1_b128` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 0.9 ± 0.9% · P99 TPOT 29.9 ± 0.2 vs 67.8 ± 4.8 ms · P99 TTFT 0.85 ± 0.14 vs 0.91 ± 0.22 s  
B=128, 36.0 req/s, `paged_kernel_graphs_packed_gqa_mixed_m1_b512` vs `paged_kernel_graphs_packed_gqa_rule`: tok/s 3.9 ± 1.4% · P99 TPOT 41.4 ± 1.0 vs 67.8 ± 4.8 ms · P99 TTFT 0.16 ± 0.02 vs 0.91 ± 0.22 s  


### Kernel engine profile

Source: [`bench/results/bench_profile_20261218T233531Z.json`](bench/results/bench_profile_20261218T233531Z.json); traces `bench/results/bench_profile_20261218T233531Z.<decode_step|prefill_*>.trace.json.gz`. host ms = exclusive Python-frame time per category from the profiler call tree; scaled column = each category's share applied to the unprofiled median.

**Decode step**, 32 rows: **43.2 ms** median (range 41.2 to 52.3, 30 steps). scheduler.py on the same batch: 59.2 ms. Same engine replaying CUDA graphs: 21.7 ms. GPU kernels busy 19.6 ms per step across 1235 launches, so the step is host-bound.

| category | share of host time | ≈ ms of the unprofiled time | GPU kernel ms |
|---|---|---|---|
| model compute, host side (projections, RoPE, norms, MLP, lm_head) | 63% | 26.1 | 15.99 |
| decode_logits inline: K/V slot writes, residual adds, reshapes | 18% | 7.4 | 0.34 |
| step bookkeeping (cat, argmax, append_token, Python loop) | 7% | 3.1 | 0.06 |
| triton attention kernel (launch path) | 7% | 3.0 | 3.17 |
| block-table construction | 4% | 1.8 | 0.00 |
| step metadata (positions, seq_lens tensors) | 0% | 0.2 | 0.00 |

**Prefill** (`_admit` of one request, median prompt, 46 tokens): **60.3 ms** median.

| category | share of host time | ≈ ms of the unprofiled time | GPU kernel ms |
|---|---|---|---|
| HF prefill forward (model(...)) | 86% | 52.1 | 17.23 |
| prompt K/V write (write_prompts) | 7% | 4.5 | 0.46 |
| admit bookkeeping (argmax, list appends) | 5% | 2.9 | 0.01 |
| tokenizer calls (chat template, tokenize, tok.eos_token_id lookups) | 1% | 0.9 | 0.00 |
| step metadata (positions, seq_lens tensors) | 0% | 0.1 | 0.00 |

**Prefill** (`_admit` of one request, longest prompt, 583 tokens): **57.9 ms** median.

| category | share of host time | ≈ ms of the unprofiled time | GPU kernel ms |
|---|---|---|---|
| HF prefill forward (model(...)) | 87% | 50.5 | 38.09 |
| prompt K/V write (write_prompts) | 7% | 4.1 | 0.60 |
| admit bookkeeping (argmax, list appends) | 3% | 2.0 | 0.01 |
| tokenizer calls (chat template, tokenize, tok.eos_token_id lookups) | 2% | 1.3 | 0.00 |
| step metadata (positions, seq_lens tensors) | 0% | 0.1 | 0.00 |

### Kernel microbenchmark

Source: [`bench/results/bench_microbench_20261224T064303Z.json`](bench/results/bench_microbench_20261224T064303Z.json) · R=64 sequences, 12 q-heads / 2 kv-heads, head_dim 128, lengths ≤ 512; median of 5 × 50 calls

| dtype | Triton kernel (ms) | gather+attend (ms) | SDPA, contiguous, enable_gqa (ms) | SDPA, contiguous, KV pre-expanded (ms) | vs gather+attend | vs best SDPA |
|---|---|---|---|---|---|---|
| float32 | 0.159 | 15.36 | 5.308 | 1.752 | 96× | 11.0× |
| bfloat16 | 0.221 | 13.82 | 5.727 | 0.801 | 63× | 3.6× |

### Greedy sampler: K4 kernel vs the torch path

Source: [`bench/results/bench_sampler_microbench_20261222T203632Z.json`](bench/results/bench_sampler_microbench_20261222T203632Z.json) · bf16 logits over 151,936 columns (std 4), NVIDIA L4, git `9af5576`; median of 5 × 50 calls. Old path: fp32 copy, divide by a temperature tensor, log_softmax, argmax, gather. K4: one pass per row.

| rows | old path (ms) | K4 kernel (ms) | speedup | argmax identical | max \|logprob error\| | rows with a tied max |
|---|---|---|---|---|---|---|
| 1 | 0.134 | 0.050 | 2.7× | yes | 2.4e-07 | 0 |
| 32 | 0.177 | 0.061 | 2.9× | yes | 4.8e-07 | 1 |
| 128 | 2.279 | 0.066 | 34.5× | yes | 4.8e-07 | 5 |

### GPU tests

Source: [`bench/results/bench_tests_20270101T032713Z.json`](bench/results/bench_tests_20270101T032713Z.json)

| test | outcome | seconds |
|---|---|---|
| `tests/test_grpo_gpu.py::test_sync_reaches_cuda_graphs[k3]` | passed | 5.05 |
| `tests/test_grpo_gpu.py::test_sync_reaches_cuda_graphs[k5]` | passed | 1.843 |
| `tests/test_grpo_gpu.py::test_trainer_logprobs_track_the_engine_after_sync` | passed | 13.178 |
| `tests/test_kernel_engine.py::test_t2a_single_decode_step` | passed | 0.287 |
| `tests/test_kernel_engine.py::test_decode_logits_vs_hf[k3]` | passed | 0.001 |
| `tests/test_kernel_engine.py::test_decode_logits_vs_hf[k5]` | passed | 0.001 |
| `tests/test_kernel_engine.py::test_t2b_kernel_engine_vs_scheduler` | passed | 17.461 |
| `tests/test_kernel_engine.py::test_cuda_graph_engine_vs_eager` | passed | 12.508 |
| `tests/test_kernel_engine.py::test_mixed_engine_vs_unmixed` | passed | 10.87 |
| `tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[8-k3]` | passed | 1.759 |
| `tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[8-k5]` | passed | 1.785 |
| `tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[6-k3]` | passed | 1.651 |
| `tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[6-k5]` | passed | 1.671 |
| `tests/test_kernel_engine.py::test_cuda_graph_padding_rows_after_shrink` | passed | 0.928 |
| `tests/test_kernel_engine.py::test_long_prompt_alone_through_mixed_graphs` | passed | 4.08 |
| `tests/test_kernel_engine.py::test_mixed_graph_vs_eager[0]` | passed | 2.022 |
| `tests/test_kernel_engine.py::test_mixed_graph_vs_eager[5]` | passed | 2.229 |
| `tests/test_kernel_engine.py::test_small_pool_defers_admission_and_never_leaks` | passed | 10.112 |
| `tests/test_kernel_engine.py::test_batched_prefill_matches_serial` | passed | 0.431 |
| `tests/test_kernel_engine.py::test_batched_prefill_engine_vs_serial` | passed | 9.081 |
| `tests/test_kernel_engine.py::test_packed_prefill_engine_vs_padded` | passed | 8.481 |
| `tests/test_kernel_engine.py::test_prompt_sharing_layout_and_block_count` | passed | 0.555 |
| `tests/test_kernel_engine.py::test_prompt_sharing_matches_separate_requests` | passed | 3.797 |
| `tests/test_kernel_engine.py::test_gqa_attention_engine_vs_k3` | passed | 13.276 |
| `tests/test_kernel_engine.py::test_seeded_sampling_reproduces_under_cuda_graphs[k3]` | passed | 21.961 |
| `tests/test_kernel_engine.py::test_seeded_sampling_reproduces_under_cuda_graphs[k5]` | passed | 21.732 |
| `tests/test_kernels.py::test_k0_softmax` | passed | 0.142 |
| `tests/test_kernels.py::test_k1_flash_decode` | passed | 0.341 |
| `tests/test_kernels.py::test_k2_paged_decode` | passed | 0.231 |
| `tests/test_kernels.py::test_k3_batched_gqa_fp32` | passed | 0.24 |
| `tests/test_kernels.py::test_k3_bf16_vs_fp32_reference` | passed | 0.017 |
| `tests/test_kernels.py::test_k3_bf16_tolerance_catches_a_wrong_block` | passed | 0.009 |
| `tests/test_kernels.py::test_k5_gqa_fp32[1]` | passed | 0.602 |
| `tests/test_kernels.py::test_k5_gqa_fp32[2]` | passed | 0.869 |
| `tests/test_kernels.py::test_k5_gqa_fp32[4]` | passed | 1.55 |
| `tests/test_kernels.py::test_k5_bf16_vs_fp32_reference[1]` | passed | 0.315 |
| `tests/test_kernels.py::test_k5_bf16_vs_fp32_reference[2]` | passed | 0.017 |
| `tests/test_kernels.py::test_k5_bf16_vs_fp32_reference[4]` | passed | 0.429 |
| `tests/test_kernels.py::test_real_rows_ignore_table_width_and_padding_rows[k3]` | passed | 0.009 |
| `tests/test_kernels.py::test_real_rows_ignore_table_width_and_padding_rows[k5]` | passed | 0.008 |
| `tests/test_kernels.py::test_k5_bf16_tolerance_catches_a_wrong_block` | passed | 0.013 |
| `tests/test_kernels.py::test_k4_argmax_logprob` | passed | 0.004 |
| `tests/test_kernels.py::test_sampler_mixed_batch_matches_its_parts` | passed | 0.024 |
| `tests/test_kernels.py::test_k6_prefill_fp32` | passed | 1.683 |
| `tests/test_kernels.py::test_k6_prefill_bf16_vs_fp32_reference` | passed | 0.015 |
| `tests/test_kernels.py::test_k6_padding_tokens_and_segments` | passed | 0.002 |

### Numerical checks (GPU)

Source: [`bench/results/bench_tests_20270101T032713Z.json`](bench/results/bench_tests_20270101T032713Z.json)

| check | measured | tolerance |
|---|---|---|
| K0 softmax, fp32 | max abs err 7.5e-09 | atol 1e-05 |
| K1 flash-decode, fp32 | max abs err 6.7e-08 | atol 0.001 |
| K2 paged, fp32 | max abs err 7.5e-08 | atol 0.001 |
| K3 batched+GQA, fp32 | max abs err 3.6e-07 | atol 0.001 |
| K3 bf16 vs fp32 math on the same inputs | max abs 0.0074 (bf16 SDPA: 0.0083); max elementwise rel 0.00387 | rel ≤ 2⁻⁷; abs ≤ 1.25× SDPA's |
| negative control: one wrong block-table entry | rel 110.8 | must exceed 2⁻⁷ |
| K5 bf16 vs fp32 math on the same inputs (2-block tiles) | max abs 0.0083, mean 2.80e-04 (bf16 SDPA: 0.0083, 2.82e-04); max elementwise rel 1.308 (SDPA 1.308) | each ≤ 1.25× SDPA's |
| K5 negative control: one wrong block-table entry | max abs 0.38 | must exceed 1.25× SDPA's 0.0083 |
| decode logits through K3, 6 prompts × 32 steps: kernel vs HF bf16 | max 0.875, mean 0.0464, top-1 100.0% | (reported) |
| … kernel vs fp32 / HF bf16 vs fp32 | max 1.088 / 1.088; mean 0.0533 / 0.0515; top-1 99.48% / 99.48% | kernel ≤ 1.25× HF bf16's error; top-1 ≥ HF bf16's − 2 pts |
| decode logits through K5, 6 prompts × 32 steps: kernel vs HF bf16 | max 0.781, mean 0.0448, top-1 100.0% | (reported) |
| … kernel vs fp32 / HF bf16 vs fp32 | max 1.150 / 1.088; mean 0.0529 / 0.0515; top-1 99.48% / 99.48% | kernel ≤ 1.25× HF bf16's error; top-1 ≥ HF bf16's − 2 pts |
| greedy, K5 engine vs K3 engine, 24 prompts, B=8, cap 64 | 17/24 identical; divergences at reference logit gaps [0.0, 0.125] | gap ≤ 2 bf16 ulps of the logit |
| T2b greedy, kernel engine vs scheduler.py, 24 prompts, B=8, cap 64 | 16/24 identical; 1028/1287 tokens before first divergence; divergences at positions [3, 6, 14, 23, 31, 44, 49, 58] with reference logit gaps [0.0, 0.125] | gap ≤ 2 bf16 ulps of the logit |

### CPU tests

Source: [`bench/results/tests_cpu_20270101T032920Z.json`](bench/results/tests_cpu_20270101T032920Z.json)

| test | outcome | seconds |
|---|---|---|
| `tests/test_cpu_equivalence.py::test_paged_engine_b2[1]` | passed | 2.426 |
| `tests/test_cpu_equivalence.py::test_paged_engine_b2[4]` | passed | 5.143 |
| `tests/test_cpu_equivalence.py::test_scheduler_matches_generate[1]` | passed | 3.039 |
| `tests/test_cpu_equivalence.py::test_scheduler_matches_generate[4]` | passed | 4.841 |
| `tests/test_cpu_equivalence.py::test_left_padded_prefill_matches_single_prompt_prefill` | passed | 2.409 |
| `tests/test_cpu_equivalence.py::test_packed_prefill_matches_single_prompt_prefill` | passed | 2.146 |
| `tests/test_cpu_equivalence.py::test_kernel_engine_matches_generate[1-default_mixed]` | passed | 2.439 |
| `tests/test_cpu_equivalence.py::test_kernel_engine_matches_generate[1-serial]` | passed | 2.402 |
| `tests/test_cpu_equivalence.py::test_kernel_engine_matches_generate[1-packed]` | passed | 2.41 |
| `tests/test_cpu_equivalence.py::test_kernel_engine_matches_generate[1-padded]` | passed | 2.423 |
| `tests/test_cpu_equivalence.py::test_kernel_engine_matches_generate[4-default_mixed]` | passed | 4.543 |
| `tests/test_cpu_equivalence.py::test_kernel_engine_matches_generate[4-serial]` | passed | 4.942 |
| `tests/test_cpu_equivalence.py::test_kernel_engine_matches_generate[4-packed]` | passed | 4.881 |
| `tests/test_cpu_equivalence.py::test_kernel_engine_matches_generate[4-padded]` | passed | 4.661 |
| `tests/test_cpu_equivalence.py::test_paged_decode_torch_matches_dense_attention` | passed | 0.001 |
| `tests/test_cpu_equivalence.py::test_admission_reserves_each_sequences_whole_answer[47-default_mixed]` | passed | 9.831 |
| `tests/test_cpu_equivalence.py::test_admission_reserves_each_sequences_whole_answer[47-packed]` | passed | 10.111 |
| `tests/test_cpu_equivalence.py::test_admission_reserves_each_sequences_whole_answer[47-padded_min4]` | passed | 9.895 |
| `tests/test_cpu_equivalence.py::test_admission_reserves_each_sequences_whole_answer[48-default_mixed]` | passed | 11.22 |
| `tests/test_cpu_equivalence.py::test_admission_reserves_each_sequences_whole_answer[48-packed]` | passed | 10.463 |
| `tests/test_cpu_equivalence.py::test_admission_reserves_each_sequences_whole_answer[48-padded_min4]` | passed | 9.659 |
| `tests/test_cpu_equivalence.py::test_admission_keeps_blocks_running_rows_may_still_grow_into[46-default_mixed]` | passed | 7.467 |
| `tests/test_cpu_equivalence.py::test_admission_keeps_blocks_running_rows_may_still_grow_into[46-separate_prefill]` | passed | 7.728 |
| `tests/test_cpu_equivalence.py::test_admission_keeps_blocks_running_rows_may_still_grow_into[47-default_mixed]` | passed | 6.992 |
| `tests/test_cpu_equivalence.py::test_admission_keeps_blocks_running_rows_may_still_grow_into[47-separate_prefill]` | passed | 7.415 |
| `tests/test_cpu_equivalence.py::test_request_that_can_never_fit_raises_and_is_dropped[default_mixed]` | passed | 0.287 |
| `tests/test_cpu_equivalence.py::test_request_that_can_never_fit_raises_and_is_dropped[separate_prefill]` | passed | 0.337 |
| `tests/test_cpu_equivalence.py::test_max_new_tokens_one_on_a_block_boundary[32-default_mixed]` | passed | 0.206 |
| `tests/test_cpu_equivalence.py::test_max_new_tokens_one_on_a_block_boundary[32-separate_prefill]` | passed | 0.178 |
| `tests/test_cpu_equivalence.py::test_max_new_tokens_one_on_a_block_boundary[31-default_mixed]` | passed | 0.219 |
| `tests/test_cpu_equivalence.py::test_max_new_tokens_one_on_a_block_boundary[31-separate_prefill]` | passed | 0.208 |
| `tests/test_cpu_equivalence.py::test_zero_new_tokens_is_rejected` | passed | 0.0 |
| `tests/test_cpu_equivalence.py::test_mixed_steps_match_separate_prefill` | passed | 30.075 |
| `tests/test_first_token.py::test_every_prefill_path_agrees_in_fp32` | passed | 20.871 |
| `tests/test_first_token.py::test_trainer_path_is_the_trainers_logprob` | passed | 2.012 |
| `tests/test_first_token.py::test_entropy_matching_on_known_data` | passed | 0.001 |
| `tests/test_first_token.py::test_entropy_matching_averages_per_prompt_with_its_standard_error` | passed | 0.0 |
| `tests/test_grpo.py::test_sync_merges_from_the_base_weights_every_time` | passed | 0.009 |
| `tests/test_grpo.py::test_attached_hooks_leave_the_forward_bit_identical` | passed | 0.007 |
| `tests/test_grpo.py::test_lora_gradient_matches_explicit_merged_weights` | passed | 0.024 |
| `tests/test_grpo.py::test_token_logprobs_match_a_full_forward_per_sequence` | passed | 0.006 |
| `tests/test_grpo.py::test_group_advantages` | passed | 0.0 |
| `tests/test_grpo.py::test_clipped_loss_values` | passed | 0.0 |
| `tests/test_grpo.py::test_micro_batches_cover_every_sample_once_within_budget` | passed | 0.0 |
| `tests/test_grpo.py::test_train_step_moves_logprobs_toward_the_advantage` | passed | 0.011 |
| `tests/test_grpo_gpu.py::test_sync_reaches_cuda_graphs[k3]` | skipped | 0.0 |
| `tests/test_grpo_gpu.py::test_sync_reaches_cuda_graphs[k5]` | skipped | 0.0 |
| `tests/test_grpo_gpu.py::test_trainer_logprobs_track_the_engine_after_sync` | skipped | 0.0 |
| `tests/test_grpo_run.py::test_resume_matches_an_uninterrupted_run` | passed | 96.974 |
| `tests/test_grpo_run.py::test_a_rollout_that_fails_raises_its_own_error_and_restores_the_base_weights` | passed | 14.241 |
| `tests/test_grpo_sync_guard.py::test_weight_writes_refuse_while_the_engine_has_requests` | passed | 1.349 |
| `tests/test_gsm8k.py::test_strict_accepts[step\n#### 18-18]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[step\n#### 18\n\n  \n-18]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[####18-18]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### 1,234-1234]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### -7--7]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### +7-7]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### $5-5]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### -$5--5]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### 18.0-18]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### 18.50-18.5]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### 0.0-0]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### -0-0]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_accepts[#### 18   -18]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[   \n]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[The answer is 18]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[#### 18\nHope that helps!]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[#### 18 dollars]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[#### abc]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[#### ]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[#### 18.]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[answer: #### 18]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[#### 18 #### 19]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_strict_rejects[####\n18]` | passed | 0.0 |
| `tests/test_gsm8k.py::test_lenient_takes_last_number_anywhere` | passed | 0.0 |
| `tests/test_gsm8k.py::test_reward` | passed | 0.0 |
| `tests/test_gsm8k.py::test_gold_parses_back` | passed | 0.014 |
| `tests/test_gsm8k.py::test_eval_ids` | passed | 0.002 |
| `tests/test_gsm8k.py::test_messages` | passed | 0.0 |
| `tests/test_gsm8k.py::test_evaluate_smoke` | passed | 1.992 |
| `tests/test_gsm8k.py::test_evaluate_scores_outputs` | passed | 0.0 |
| `tests/test_harness_static.py::test_static_admits_only_into_an_empty_engine` | passed | 13.895 |
| `tests/test_harness_static.py::test_continuous_does_join_running_batches` | passed | 5.805 |
| `tests/test_kernel_engine.py::test_t2a_single_decode_step` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_decode_logits_vs_hf[k3]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_decode_logits_vs_hf[k5]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_t2b_kernel_engine_vs_scheduler` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_cuda_graph_engine_vs_eager` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_mixed_engine_vs_unmixed` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[8-k3]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[8-k5]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[6-k3]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[6-k5]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_cuda_graph_padding_rows_after_shrink` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_long_prompt_alone_through_mixed_graphs` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_mixed_graph_vs_eager[0]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_mixed_graph_vs_eager[5]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_small_pool_defers_admission_and_never_leaks` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_batched_prefill_matches_serial` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_batched_prefill_engine_vs_serial` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_packed_prefill_engine_vs_padded` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_prompt_sharing_layout_and_block_count` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_prompt_sharing_matches_separate_requests` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_gqa_attention_engine_vs_k3` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_seeded_sampling_reproduces_under_cuda_graphs[k3]` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_seeded_sampling_reproduces_under_cuda_graphs[k5]` | skipped | 0.0 |
| `tests/test_kernel_engine_rl.py::test_eos_ids_are_both_qwen_end_tokens` | passed | 0.0 |
| `tests/test_kernel_engine_rl.py::test_any_eos_id_stops_generation[0]` | passed | 1.186 |
| `tests/test_kernel_engine_rl.py::test_any_eos_id_stops_generation[3]` | passed | 1.446 |
| `tests/test_kernel_engine_rl.py::test_max_new_tokens_one_yields_one_token` | passed | 0.3 |
| `tests/test_kernel_engine_rl.py::test_run_returns_only_this_calls_completions` | passed | 0.609 |
| `tests/test_kernel_engine_rl.py::test_prompt_forms_agree` | passed | 2.46 |
| `tests/test_kernel_engine_rl.py::test_system_message_changes_the_prompt` | passed | 0.252 |
| `tests/test_kernel_engine_rl.py::test_sampler_draws_the_truncated_tempered_distribution` | passed | 0.074 |
| `tests/test_kernel_engine_rl.py::test_full_distribution_rows_ignore_other_rows_top_p` | passed | 0.212 |
| `tests/test_kernel_engine_rl.py::test_draw_at_the_top_of_the_cdf_stays_in_the_nucleus` | passed | 0.0 |
| `tests/test_kernel_engine_rl.py::test_sampler_resolves_a_token_far_below_fp32_resolution` | passed | 0.0 |
| `tests/test_kernel_engine_rl.py::test_sampler_greedy_rows_take_argmax_in_a_mixed_batch` | passed | 0.0 |
| `tests/test_kernel_engine_rl.py::test_sampler_is_stable_under_tiny_logit_noise[1.0]` | passed | 0.027 |
| `tests/test_kernel_engine_rl.py::test_sampler_is_stable_under_tiny_logit_noise[0.95]` | passed | 0.028 |
| `tests/test_kernel_engine_rl.py::test_fixed_seed_reproduces_samples_and_is_batch_independent` | passed | 9.721 |
| `tests/test_kernel_engine_rl.py::test_group_samples_differ_and_draw_their_own_first_token` | passed | 2.495 |
| `tests/test_kernel_engine_rl.py::test_logprobs_match_teacher_forced_recompute` | passed | 2.757 |
| `tests/test_kernels.py::test_k0_softmax` | skipped | 0.0 |
| `tests/test_kernels.py::test_k1_flash_decode` | skipped | 0.0 |
| `tests/test_kernels.py::test_k2_paged_decode` | skipped | 0.0 |
| `tests/test_kernels.py::test_k3_batched_gqa_fp32` | skipped | 0.0 |
| `tests/test_kernels.py::test_k3_bf16_vs_fp32_reference` | skipped | 0.0 |
| `tests/test_kernels.py::test_k3_bf16_tolerance_catches_a_wrong_block` | skipped | 0.0 |
| `tests/test_kernels.py::test_k5_gqa_fp32[1]` | skipped | 0.0 |
| `tests/test_kernels.py::test_k5_gqa_fp32[2]` | skipped | 0.0 |
| `tests/test_kernels.py::test_k5_gqa_fp32[4]` | skipped | 0.0 |
| `tests/test_kernels.py::test_k5_bf16_vs_fp32_reference[1]` | skipped | 0.0 |
| `tests/test_kernels.py::test_k5_bf16_vs_fp32_reference[2]` | skipped | 0.0 |
| `tests/test_kernels.py::test_k5_bf16_vs_fp32_reference[4]` | skipped | 0.0 |
| `tests/test_kernels.py::test_real_rows_ignore_table_width_and_padding_rows[k3]` | skipped | 0.0 |
| `tests/test_kernels.py::test_real_rows_ignore_table_width_and_padding_rows[k5]` | skipped | 0.0 |
| `tests/test_kernels.py::test_k5_bf16_tolerance_catches_a_wrong_block` | skipped | 0.0 |
| `tests/test_kernels.py::test_k4_argmax_logprob` | skipped | 0.0 |
| `tests/test_kernels.py::test_sampler_mixed_batch_matches_its_parts` | skipped | 0.0 |
| `tests/test_kernels.py::test_k6_prefill_fp32` | skipped | 0.0 |
| `tests/test_kernels.py::test_k6_prefill_bf16_vs_fp32_reference` | skipped | 0.0 |
| `tests/test_kernels.py::test_k6_padding_tokens_and_segments` | skipped | 0.0 |
| `tests/test_kv_cache.py::test_kv_cache_a1_b1` | passed | 0.005 |
| `tests/test_kv_cache.py::test_write_prompt_matches_per_token_scatter[1]` | passed | 0.0 |
| `tests/test_kv_cache.py::test_write_prompt_matches_per_token_scatter[15]` | passed | 0.0 |
| `tests/test_kv_cache.py::test_write_prompt_matches_per_token_scatter[16]` | passed | 0.0 |
| `tests/test_kv_cache.py::test_write_prompt_matches_per_token_scatter[17]` | passed | 0.001 |
| `tests/test_kv_cache.py::test_write_prompt_matches_per_token_scatter[50]` | passed | 0.001 |
| `tests/test_kv_cache.py::test_reserve_is_all_or_nothing` | passed | 0.0 |
| `tests/test_kv_cache.py::test_write_prompt_refuses_when_pool_is_short` | passed | 0.0 |
| `tests/test_kv_cache.py::test_last_token_slots_match_block_table_physical` | passed | 0.0 |
| `tests/test_kv_cache.py::test_write_prompts_batched_matches_one_at_a_time` | passed | 0.001 |
| `tests/test_kv_cache.py::test_write_prompts_packed_matches_one_at_a_time` | passed | 0.001 |
| `tests/test_kv_cache.py::test_write_prompts_is_all_or_nothing` | passed | 0.0 |
| `tests/test_kv_cache.py::test_refcounted_free_returns_block_only_at_zero` | passed | 0.0 |
| `tests/test_kv_cache.py::test_fork_shares_full_blocks_and_copies_the_tail[16]` | passed | 0.0 |
| `tests/test_kv_cache.py::test_fork_shares_full_blocks_and_copies_the_tail[40]` | passed | 0.0 |
| `tests/test_kv_cache.py::test_child_writes_never_touch_shared_blocks` | passed | 0.0 |
| `tests/test_kv_cache.py::test_freeing_a_forked_group_in_any_order_returns_every_block` | passed | 0.0 |
| `tests/test_kv_cache.py::test_fork_is_all_or_nothing_when_tail_blocks_run_out` | passed | 0.0 |
| `tests/test_logprob_mismatch.py::test_fp32_trainer_matches_engine` | passed | 0.0 |
| `tests/test_logprob_mismatch.py::test_buckets_cover_every_token` | passed | 0.0 |
| `tests/test_logprob_mismatch.py::test_batch_composition_compares_same_seeds` | passed | 0.0 |
| `tests/test_logprob_mismatch.py::test_result_is_json_serializable` | passed | 0.0 |
| `tests/test_logprob_mismatch.py::test_ranks_from_logits_counts_strictly_greater_and_ties_share_a_rank` | passed | 0.0 |
| `tests/test_logprob_mismatch.py::test_rank_flip_stats_on_known_flips` | passed | 0.0 |
| `tests/test_min_admit.py::test_default_min_admit_is_the_measured_best_at_both_measured_batch_sizes` | passed | 0.004 |
| `tests/test_min_admit.py::test_queue_shorter_than_min_admit_is_admitted_at_once` | passed | 0.004 |
| `tests/test_min_admit.py::test_queue_at_least_min_admit_waits_for_min_admit_free_slots` | passed | 0.011 |
| `tests/test_min_admit.py::test_request_waits_behind_pending_riders_instead_of_being_dropped` | passed | 0.0 |
| `tests/test_static_batch.py::test_static_batch_leaves_the_tokenizer_alone_and_matches_generate` | passed | 9.083 |
| `tests/test_vllm_harness.py::test_prompt_ids_are_what_the_engine_prefills` | passed | 0.014 |
| `tests/test_vllm_harness.py::test_padded_prefill_replay_matches_the_engine` | passed | 0.172 |
| `tests/test_vllm_harness.py::test_vllm_parts_combine_into_the_single_call_result` | passed | 0.001 |

### Paging accounting

Source: [`bench/results/paging_experiment_20261218T010032Z.json`](bench/results/paging_experiment_20261218T010032Z.json) · accounting simulation: no model, final lengths only; 1000 sequences, budget 512 blocks × 16 tokens

| mix | contiguous concurrent | paged concurrent | ratio | contiguous util | paged util |
|---|---|---|---|---|---|
| 10% long | 16 | 86 | 5.38× | 16.5% | 92.1% |
| 30% long | 16 | 48 | 3.00× | 39.3% | 95.5% |
| 50% long | 16 | 32 | 2.00× | 46.3% | 96.8% |

## Repo layout

```text
engine.py              # model load, single-request loop, static-batch baseline   (Phase 0)
scheduler.py           # continuous batching + persistent batched KV cache         (Phase 1)
kv_cache.py            # block allocator, block table, free pool, PagedKVCache      (Phase 2)
paged_engine.py        # paged generation via gather + SDPA                         (Phase 2)
paged_attention.py     # Triton kernels: softmax -> flash-decode -> paged -> GQA    (Phase 4)
paged_kernel_engine.py # generation through the kernel (owns the decode forward)    (Phase 4)
pyproject.toml         # pinned dependencies; the Modal image installs from this file
bench/
  ab_benchmark.py      # the benchmark: 4 engines, closed and open loop, raw per-request records
  modal_run.py         # runs every GPU job on a Modal L4 and writes bench/results/*.json
  profile_kernel_engine.py  # torch.profiler breakdown of the kernel engine
  kernel_microbench.py # kernel vs gather+attend vs SDPA
  sampler_microbench.py  # greedy sampler: K4 argmax+logprob kernel vs the torch path
  vllm_baseline.py     # real vLLM as a baseline only, in its own Modal image
  paging_experiment.py # paged vs pad-to-max concurrency (accounting, no model)
  make_prompts.py      # rebuilds bench/prompts/*.jsonl from pinned sources
  report.py            # renders this README's tables from bench/results/
  results/             # every committed number, with provenance
  metrics.py, modal_kernel.py, modal_tier2.py   # older runners, superseded by modal_run.py
tests/                 # pytest: CPU tests locally, GPU tests on Modal
```

## Reproducing

```bash
pip install -e ".[test,modal]"        # pinned versions from pyproject.toml

# CPU: allocator, scheduler and paged-engine correctness, paging accounting
python -m pytest                      # GPU tests are skipped without CUDA
python bench/paging_experiment.py

# GPU (Modal L4): each job writes bench/results/<job>_<timestamp>.json
modal token new
modal run bench/modal_run.py --job smoke       # ~5 GPU-min
modal run bench/modal_run.py --job legacy      # ~8 GPU-min
modal run bench/modal_run.py --job closed      # ~45 GPU-min
modal run bench/modal_run.py --job open        # ~33 GPU-min
modal run bench/modal_run.py --job profile     # ~9 GPU-min
modal run bench/modal_run.py --job microbench  # <1 GPU-min
modal run bench/modal_run.py --job tests       # ~1 GPU-min, pytest -m gpu
modal run bench/modal_run.py --job vllm        # ~22 GPU-min, engine vs vLLM 0.35.0 (own image)
modal run bench/modal_run.py --job sampler_microbench  # <1 GPU-min, greedy sampler: K4 vs torch

python bench/report.py                # regenerate the tables below
```

Non-smoke jobs refuse to run from a dirty git tree, so every result maps to a commit.

