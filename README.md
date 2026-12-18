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
| Continuous vs static batching, 1000 Dolly prompts, all arriving at once, B=32 | 381.5 ± 1.2 vs 297.1 ± 1.2 output tok/s, **1.28×**. P99 latency 219 s vs 278 s, 1.27× lower | [closed](bench/results/bench_closed_20261218T013937Z.json) |
| Same comparison on the original 16-prompt workload, N=100, B=16 | 246.9 vs 157.8 tok/s, **1.56 ± 0.02×**. P99 latency 1.55× lower | [legacy](bench/results/bench_legacy_20261218T010152Z.json) |
| Continuous vs static under Poisson arrivals, 4 rates | P99 latency 1.8× to 2.0× lower at every rate. Throughput 1.25× and 1.29× once load exceeds static's capacity | [open](bench/results/bench_open_20261218T013632Z.json) |
| Paged vs pad-to-max KV allocation (accounting simulation, no model) | 2.0×, 3.0× and 5.4× more concurrent sequences for 50%, 30% and 10% long sequences. Utilization 46.3%, 39.3%, 16.5% becomes 96.8%, 95.5%, 92.1% | [paging](bench/results/paging_experiment_20261218T010032Z.json) |
| Triton paged decode kernel vs the per-sequence gather it replaces (microbenchmark) | 0.159 vs 15.9 ms, **100×** (fp32). Against SDPA on an already-contiguous cache in bf16, 3.6× | [microbench](bench/results/bench_microbench_20261218T010752Z.json) |
| Full generation through the kernel (`paged_kernel_engine.py`), same 1000 prompts | 212.7 ± 0.5 tok/s, **0.56× the contiguous engine**. The per-row Python K/V scatter loop is 58% of each decode step's host time | [closed](bench/results/bench_closed_20261218T013937Z.json), [profile](bench/results/bench_profile_20261218T011618Z.json) |
| Kernel numerics | fp32 max error ≤ 3.6e-7. bf16 within one bf16 ulp of fp32 math. Over 192 decode steps, the kernel engine's logit error vs fp32 equals HF bf16's own (max 1.09, top-1 99.48% for both) | [tests](bench/results/bench_tests_20261218T010410Z.json) |

What changed from the previous version of this README: the 1.50× throughput claim holds on
its original workload (1.56×) and shrinks to 1.28× on 1000 real prompts. The absolute
tok/s numbers came in about 30% lower than the June run for every engine, so the ratios hold
while the absolute numbers do not. "Equal memory" only held on the short legacy prompts:
on Dolly, static batching pads every batch to its longest prompt and peaks at 13.8 GB
against 6.1 GB for continuous. The "~0.15 logit error" was one decode step; across 192 steps
the maximum is 0.875 against HF bf16.

## Methodology and caveats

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
- **Host-bound, so the CPU matters.** The engines spend most of each step in Python, not on
  the GPU (a kernel-engine decode step is 78 ms with 22 ms of GPU work). Absolute tok/s
  therefore depends on the host CPU Modal assigns, which the sandbox does not report. This is
  the likely reason for the ~30% gap from the June numbers. That is an inference, not
  measured.
- **Not measured.** The paged-gather engine was not run on the 1000-prompt workload: at about
  85 tok/s one run costs ~16 GPU-minutes, over this round's budget. Its number comes from the
  legacy workload. GSM8K prompts are prepared in `bench/prompts/` but not benchmarked.

## The core ideas

- **Prefill vs decode.** Prefill processes the whole prompt in one pass and is compute-bound.
  Decode emits one token per step and rereads all model weights from HBM each step, so it is
  memory-bound. The KV cache makes decode tractable: cache K and V, which every future query
  reuses, not Q, which is used once.
- **Why batching helps.** Decode pays a fixed cost per step, so batching spreads it across B
  sequences. On a GPU that fixed cost is the weight reload. In this codebase it is also the
  Python work per step, because the engines are host-bound (see the profile below).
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

End to end, the engine built around the kernel is slower than the contiguous engine, not
faster: 212.7 vs 381.5 tok/s. The profile explains why. The kernel itself is 2.8 ms of GPU
time per decode step. The step takes 78 ms, and 58% of its host time is a Python loop that
writes each row's new K/V into the pool, one small copy per row per layer per K/V (1,792
copies per step at 32 rows). Prefill is worse: `scatter_prompt` copies the prompt into the
pool one token at a time, 95% of a 583-token prompt's admission time. The kernel removed the
gather; the remaining bottleneck is host-side bookkeeping around it.

## Honest limitations

- Greedy decoding only. No sampling, no logprobs.
- No HTTP API. Callers use the Python engine directly.
- The engines are host-bound. Python work per step, not GPU time, limits throughput.
- The kernel engine is slower than the contiguous engine end to end, because of the
  per-token and per-row Python scatter (see the profile).
- No preemption. If the paged pool runs out of blocks, `paged_engine.py` leaks the partial
  blocks or silently drops K/V, and `paged_kernel_engine.py` can overwrite the previous token's
  K/V. Benchmarks size the pool so this cannot happen and assert that no block leaks.
- Only `<|im_end|>` stops generation (the model also emits `<|endoftext|>`), and
  `max_new_tokens=1` yields 2 tokens.
- In bf16 the kernel engine and `scheduler.py` produce different greedy text for some prompts.
  On 24 prompts, 16 were identical and every divergence happened at a bf16 tie: the two tokens'
  logits differed by 0 or 0.125.
- Per-request prefill (batch size 1), one GPU.

## Full results

Generated by `python bench/report.py` from the newest committed file of each kind.

### Legacy configuration

Source: [`bench/results/bench_legacy_20261218T010152Z.json`](bench/results/bench_legacy_20261218T010152Z.json) · workload `legacy`, N=100, B=16, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `4cde55c`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| static | 157.8 ± 0.3 | 3.08 ± 0.01 | 21.42 ± 0.03 | 32.14 ± 0.06 | 32.51 ± 0.06 | 32.51 ± 0.06 | 16.14 ± 0.05 | 32.18 ± 0.06 | 3348 ± 0 |
| continuous | 246.9 ± 2.4 | 4.70 ± 0.08 | 9.45 ± 0.11 | 17.64 ± 0.23 | 20.97 ± 0.28 | 21.26 ± 0.38 | 7.83 ± 0.02 | 16.12 ± 0.14 | 3334 ± 2 |
| paged_gather | 83.3 ± 0.3 | 1.59 ± 0.01 | 29.80 ± 0.06 | 56.52 ± 0.38 | 62.47 ± 0.65 | 63.08 ± 0.46 | 24.84 ± 0.07 | 51.53 ± 0.28 | 3399 ± 0 |
| paged_kernel | 177.5 ± 0.4 | 3.37 ± 0.01 | 14.55 ± 0.13 | 26.37 ± 0.09 | 29.09 ± 0.08 | 29.69 ± 0.07 | 12.00 ± 0.15 | 24.43 ± 0.10 | 3232 ± 0 |

continuous ÷ static throughput: 1.56 ± 0.02× · static ÷ continuous P99 latency: 1.55 ± 0.02× (above 1 means continuous is better)  
paged_gather ÷ static throughput: 0.53 ± 0.00× · static ÷ paged_gather P99 latency: 0.52 ± 0.01× (above 1 means paged_gather is better)  
paged_kernel ÷ static throughput: 1.13 ± 0.00× · static ÷ paged_kernel P99 latency: 1.12 ± 0.00× (above 1 means paged_kernel is better)


### Closed loop, N=1000

Source: [`bench/results/bench_closed_20261218T013937Z.json`](bench/results/bench_closed_20261218T013937Z.json) · workload `dolly15k`, N=1000, B=32, max_new_tokens=128, 3 reps, bfloat16, greedy, NVIDIA L4, git `4cde55c`

| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |
|---|---|---|---|---|---|---|---|---|---|
| static | 297.1 ± 1.2 | 3.53 ± 0.01 | 136.67 ± 0.47 | 255.80 ± 0.96 | 277.66 ± 1.05 | 283.37 ± 1.17 | 129.19 ± 0.46 | 269.32 ± 1.01 | 13796 ± 0 |
| continuous | 381.5 ± 1.2 | 4.52 ± 0.01 | 106.61 ± 0.63 | 197.93 ± 0.56 | 219.32 ± 0.69 | 221.16 ± 0.69 | 100.87 ± 0.61 | 213.58 ± 0.67 | 6112 ± 0 |
| paged_kernel | 212.7 ± 0.5 | 2.53 ± 0.01 | 196.93 ± 0.24 | 359.50 ± 0.90 | 393.34 ± 1.03 | 394.75 ± 0.96 | 186.33 ± 0.23 | 383.54 ± 1.07 | 4717 ± 0 |

continuous ÷ static throughput: 1.28 ± 0.00× · static ÷ continuous P99 latency: 1.27 ± 0.00× (above 1 means continuous is better)  
paged_kernel ÷ static throughput: 0.72 ± 0.00× · static ÷ paged_kernel P99 latency: 0.71 ± 0.00× (above 1 means paged_kernel is better)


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


### Kernel engine profile

Source: [`bench/results/bench_profile_20261218T011618Z.json`](bench/results/bench_profile_20261218T011618Z.json); traces `bench/results/bench_profile_20261218T011618Z.<decode_step|prefill_*>.trace.json.gz`. host ms = exclusive Python-frame time per category from the profiler call tree; scaled column = each category's share applied to the unprofiled median.

**Decode step**, 32 rows: **77.7 ms** median (range 75.8 to 82.7, 30 steps). scheduler.py on the same batch: 55.4 ms. GPU kernels busy 21.9 ms per step across 2962 launches, so the step is host-bound.

| category | share of host time | ≈ ms of the unprofiled time | GPU kernel ms |
|---|---|---|---|
| decode_logits inline: per-row K/V scatter loop, residual adds, reshapes | 58% | 44.5 | 3.02 |
| model compute, host side (projections, RoPE, norms, MLP, lm_head) | 31% | 24.0 | 16.03 |
| triton attention kernel (launch path) | 3% | 2.4 | 2.75 |
| step bookkeeping (cat, argmax, append_token, Python loop) | 3% | 2.4 | 0.05 |
| block-table construction | 2% | 1.6 | 0.00 |
| .item() syncs | 1% | 0.8 | 0.00 |
| step metadata (positions, seq_lens tensors) | 1% | 0.5 | 0.00 |
| tokenizer calls (chat template, tokenize, tok.eos_token_id lookups) | 0% | 0.2 | 0.00 |

**Prefill** (`_admit` of one request, median prompt, 46 tokens): **125.4 ms** median.

| category | share of host time | ≈ ms of the unprofiled time | GPU kernel ms |
|---|---|---|---|
| python scatter (prefill: scatter_prompt) | 65% | 81.5 | 4.92 |
| HF prefill forward (model(...)) | 33% | 41.0 | 17.54 |
| admit bookkeeping (argmax, list appends) | 1% | 1.7 | 0.01 |
| tokenizer calls (chat template, tokenize, tok.eos_token_id lookups) | 1% | 0.8 | 0.00 |
| .item() syncs | 0% | 0.1 | 0.00 |

**Prefill** (`_admit` of one request, longest prompt, 583 tokens): **1047.8 ms** median.

| category | share of host time | ≈ ms of the unprofiled time | GPU kernel ms |
|---|---|---|---|
| python scatter (prefill: scatter_prompt) | 95% | 989.9 | 62.41 |
| HF prefill forward (model(...)) | 5% | 53.0 | 37.29 |
| tokenizer calls (chat template, tokenize, tok.eos_token_id lookups) | 0% | 3.2 | 0.00 |
| admit bookkeeping (argmax, list appends) | 0% | 1.1 | 0.01 |
| .item() syncs | 0% | 0.1 | 0.00 |

### Kernel microbenchmark

Source: [`bench/results/bench_microbench_20261218T010752Z.json`](bench/results/bench_microbench_20261218T010752Z.json) · R=64 sequences, 12 q-heads / 2 kv-heads, head_dim 128, lengths ≤ 512; median of 5 × 50 calls

| dtype | Triton kernel (ms) | gather+attend (ms) | SDPA, contiguous, enable_gqa (ms) | SDPA, contiguous, KV pre-expanded (ms) | vs gather+attend | vs best SDPA |
|---|---|---|---|---|---|---|
| float32 | 0.159 | 15.93 | 5.294 | 1.681 | 100× | 10.6× |
| bfloat16 | 0.221 | 13.82 | 5.722 | 0.800 | 63× | 3.6× |

### GPU tests

Source: [`bench/results/bench_tests_20261218T010410Z.json`](bench/results/bench_tests_20261218T010410Z.json)

| test | outcome | seconds |
|---|---|---|
| `tests/test_kernel_engine.py::test_t2a_single_decode_step` | passed | 13.455 |
| `tests/test_kernel_engine.py::test_decode_logits_vs_hf` | passed | 0.002 |
| `tests/test_kernel_engine.py::test_t2b_kernel_engine_vs_scheduler` | passed | 21.657 |
| `tests/test_kernels.py::test_k0_softmax` | passed | 0.133 |
| `tests/test_kernels.py::test_k1_flash_decode` | passed | 0.352 |
| `tests/test_kernels.py::test_k2_paged_decode` | passed | 0.25 |
| `tests/test_kernels.py::test_k3_batched_gqa_fp32` | passed | 0.267 |
| `tests/test_kernels.py::test_k3_bf16_vs_fp32_reference` | passed | 0.265 |
| `tests/test_kernels.py::test_k3_bf16_tolerance_catches_a_wrong_block` | passed | 0.009 |

### Numerical checks (GPU)

Source: [`bench/results/bench_tests_20261218T010410Z.json`](bench/results/bench_tests_20261218T010410Z.json)

| check | measured | tolerance |
|---|---|---|
| K0 softmax, fp32 | max abs err 7.5e-09 | atol 1e-05 |
| K1 flash-decode, fp32 | max abs err 6.7e-08 | atol 0.001 |
| K2 paged, fp32 | max abs err 7.5e-08 | atol 0.001 |
| K3 batched+GQA, fp32 | max abs err 3.6e-07 | atol 0.001 |
| K3 bf16 vs fp32 math on the same inputs | max abs 0.0074 (bf16 SDPA: 0.0083); max elementwise rel 0.00387 | rel ≤ 2⁻⁷; abs ≤ 1.25× SDPA's |
| negative control: one wrong block-table entry | rel 110.8 | must exceed 2⁻⁷ |
| decode logits, 6 prompts × 32 steps: kernel vs HF bf16 | max 0.875, mean 0.0464, top-1 100.0% | (reported) |
| … kernel vs fp32 / HF bf16 vs fp32 | max 1.088 / 1.088; mean 0.0533 / 0.0515; top-1 99.48% / 99.48% | kernel ≤ 1.25× HF bf16's error; top-1 ≥ HF bf16's − 2 pts |
| T2b greedy, kernel engine vs scheduler.py, 24 prompts, B=8, cap 64 | 16/24 identical; 1028/1287 tokens before first divergence; divergences at positions [3, 6, 14, 23, 31, 44, 49, 58] with reference logit gaps [0.0, 0.125] | gap ≤ 2 bf16 ulps of the logit |

### CPU tests

Source: [`bench/results/tests_cpu_20261218T010100Z.json`](bench/results/tests_cpu_20261218T010100Z.json)

| test | outcome | seconds |
|---|---|---|
| `tests/test_cpu_equivalence.py::test_paged_engine_b2[1]` | passed | 2.556 |
| `tests/test_cpu_equivalence.py::test_paged_engine_b2[4]` | passed | 5.194 |
| `tests/test_cpu_equivalence.py::test_scheduler_matches_generate[1]` | passed | 2.392 |
| `tests/test_cpu_equivalence.py::test_scheduler_matches_generate[4]` | passed | 4.999 |
| `tests/test_kernel_engine.py::test_t2a_single_decode_step` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_decode_logits_vs_hf` | skipped | 0.0 |
| `tests/test_kernel_engine.py::test_t2b_kernel_engine_vs_scheduler` | skipped | 0.0 |
| `tests/test_kernels.py::test_k0_softmax` | skipped | 0.0 |
| `tests/test_kernels.py::test_k1_flash_decode` | skipped | 0.0 |
| `tests/test_kernels.py::test_k2_paged_decode` | skipped | 0.0 |
| `tests/test_kernels.py::test_k3_batched_gqa_fp32` | skipped | 0.0 |
| `tests/test_kernels.py::test_k3_bf16_vs_fp32_reference` | skipped | 0.0 |
| `tests/test_kv_cache.py::test_kv_cache_a1_b1` | passed | 0.006 |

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

python bench/report.py                # regenerate the tables below
```

Non-smoke jobs refuse to run from a dirty git tree, so every result maps to a commit.

