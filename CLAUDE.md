# CLAUDE.md — mini-vLLM inference server (teaching build)

## What this project is
A minimal high-throughput LLM inference server ("mini-vLLM"). I serve a small
off-the-shelf model, but I write the serving layer myself: generation loop,
KV cache, continuous-batching scheduler, paged cache, OpenAI-compatible API.
The model is not the point — the infrastructure around it is.

Target resume bullet (everything serves making this true and defensible):
> Built a continuous-batching LLM inference server with a paged KV-cache,
> sustaining Nx the throughput of static batching at a fixed P99 latency
> budget on Qwen2.5-1.5B / L4.

## How you (Claude Code) must work with me — READ THIS FIRST
You may write any code here, including the core engine (decode loop, scheduler, KV
cache, pager, kernels). The bar for every change:

- **Every engine change needs a test.** Correctness first: compare against a reference
  (HF forward, the previous code path, or an fp32 run) and show the test fails on a
  seeded bug. Tolerances come from a measurement and the reason sits next to them.
- **Every performance claim needs a committed benchmark result.** Run it through
  `modal run bench/modal_run.py --job ...` from a clean tree, commit the JSON in
  bench/results/, and regenerate the README tables with `python bench/report.py`. A
  number without a committed file doesn't go in the README.
- **Estimate GPU-minutes before launching Modal jobs**, smoke-test first, and say the
  total. Ask before a round goes past ~2 GPU-hours.
- **Explain what changed and why** so I can defend it: the mechanism, the profile or
  number that motivated it, and how vLLM / TGI do the same thing.
- **Flag scope creep** instead of silently adding features.

## About me (calibration)
Rising-junior CS student, strong systems/backend engineer (Rust, Go, Python,
C/C++, Linux, Docker, networking). Comfortable with OS concepts (this matters —
paged KV cache is literally virtual-memory page tables). I am converting
theoretical knowledge of inference internals into a real, benchmarked artifact.
Targeting inference-serving internships. Push me; correct me.

## Concepts I'm mastering (teach toward these, in this order)
1. Prefill vs decode — different compute/memory profiles. Prefill processes the
   whole prompt at once (compute-bound); decode emits one token/step and reloads
   all weights from HBM each step (memory-bound).
2. Why batch size is memory-bound, not compute-bound — batching amortizes the
   per-step weight load across B sequences; the ceiling is KV-cache memory.
3. Static vs continuous batching — where GPU time is lost to padding and to
   waiting for the longest sequence; iteration-level batching fixes both.
4. Paged KV cache — fragmentation from contiguous per-sequence allocation;
   block tables + free-block pool; why paging raises achievable concurrency.
5. TTFT vs throughput tradeoff — prefill and decode compete for the GPU;
   scheduling decisions move you along the Pareto curve.
6. (Stretch) speculative decoding and prefix caching.

## Components
1. Generation loop I control — HF transformers for weights/forward only; I own
   the decode loop, sampling, and KV cache feedback (`past_key_values`).
2. Continuous (in-flight) batching — token-level scheduler: each step, run one
   decode across all active sequences, retire finished ones, admit queued ones
   the instant capacity frees. This is the throughput win and the MVP core.
3. Benchmark harness — async load generator + metrics across rising concurrency,
   vs a static-batching baseline. Produces the headline number.
4. OpenAI-compatible HTTP API + SSE streaming (FastAPI + uvicorn).

## Phases — ship MVP first, then layer. Do not skip ahead.
- **Phase 0 — Baseline.** Single-request generation loop + naive static-batch
  generation on the small model; wire up the metrics harness. Output: the
  baseline throughput/latency curve to beat.
- **Phase 1 — Continuous batching.** The token-level scheduler. This is the core.
  *Done = MVP shippable and I have the headline metric.* If nothing else ships,
  this alone is the bullet.
- **Phase 2 — Paged KV cache (stretch).** Block-based KV allocation (16 tokens/
  block) + per-sequence block table + free-block pool. PyTorch-achievable version
  = block allocation + gather over non-contiguous blocks (slower per-op, proves
  the concept, yields a max-concurrency / memory-utilization metric). True
  kernel-level PagedAttention is out of scope unless explicitly revisited.
- **Phase 3 — pick one (stretch).** Speculative decoding OR prefix caching.
  Adds a second metric. Do not start before Phase 0-1 ships.

## Benchmark methodology (interviewers will probe this — keep it credible)
- Measure: total output tok/s, TTFT, TPOT/inter-token latency, P50/P99 latency,
  peak GPU memory.
- Load: concurrent requests with a realistic prompt/output length mix (synthetic
  or sampled from ShareGPT), sweeping QPS upward.
- Baseline: static batching (pad-to-max). Show the Pareto curve where continuous
  batching sustains higher throughput at the same P99.
- Headline: "Nx throughput at fixed P99 TTFT."

## Stack, model, hardware — LOCKED, do not substitute
- Stack: Python, PyTorch, HF transformers, FastAPI + uvicorn, asyncio load script.
- The lock is on the engine, not on baselines: real vLLM runs as a comparison point only, in
  bench/vllm_baseline.py with its own pinned Modal image; no engine module imports it.
- Model: **Qwen2.5-1.5B-Instruct**. Chosen on purpose for being boring: small,
  dense (NOT MoE), GQA, Apache-2.0, no thinking-mode, well-supported in HF. Do
  not suggest a "better"/newer/larger/MoE/reasoning model — model quality is
  irrelevant to this project and fancier architectures muddy the systems story.
- Hardware: single L4 or A10 (24GB) on Modal. CPU is fine for all correctness
  work; use the GPU only for benchmark runs. Skip T4.
- Note: a 1.5B model on 24GB has so much KV headroom that the memory wall may
  not appear until very high concurrency. To demonstrate the memory-bound regime
  cleanly, we cap the KV-cache budget to a fixed number of blocks (this is what
  paging manages — dovetails with Phase 2). Flag this; don't act on it yet.

## Repo layout
Flat modules at the repo root (no package, no HTTP API yet):
  engine.py              # model load (module global), generate(), static_batch_generate()
  scheduler.py           # continuous batching over a persistent contiguous KV cache
  kv_cache.py            # BlockAllocator, BlockTable, PagedKVCache (16-token blocks)
  paged_engine.py        # continuous batching through the paged cache (gather + HF forward)
  paged_attention.py     # Triton kernels K0-K5 (softmax -> flash-decode -> paged -> batched+GQA -> argmax+logprob -> GQA-grouped)
  paged_kernel_engine.py # continuous batching with decode attention through a Triton kernel (K5 default, K3)
  bench/                 # harness (ab_benchmark.py), Modal runner (modal_run.py), profiler,
                         # microbench, prompt sets, report.py, results/ (raw JSON per run)
  tests/                 # pytest: CPU tests locally, GPU tests via `modal run bench/modal_run.py --job tests`
  pyproject.toml         # pinned deps; the Modal image installs from it

## Current state (where we are right now)
- Phases 0, 1, 2 and the Triton kernel work (decode attention through a paged pool,
  wired into paged_kernel_engine.py) are built. Engines are driven from Python (submit()/run()); there is no HTTP/OpenAI API.
  paged_kernel_engine.py samples (temperature, top-p, per-request seed) and returns per-token
  fp32 logprobs; the other engines are greedy-only. Greedy rows' argmax and logprob come from
  one Triton pass (K4, paged_attention.argmax_logprob); sampled rows still build their full
  tempered distribution for the CDF.
- Phase 0 of the RL plan (reproducibility) is done: every README number is regenerated
  by `python bench/report.py` from a committed JSON in bench/results/ (git SHA, GPU,
  versions, config, raw per-request records). Re-run a benchmark with
  `modal run bench/modal_run.py --job <smoke|legacy|closed|open|profile|microbench|tests>`.
- Known bugs in the older engines (scheduler.py, paged_engine.py), not fixed: paged-pool
  exhaustion leaks blocks or silently drops K/V in paged_engine.py; only `<|im_end|>` stops
  generation; max_new_tokens=1 yields 2 tokens; run() never clears `completed`.
  paged_kernel_engine.py has none of these: it stops on both EOS ids, run() returns only that
  call's completions, and admission reserves each sequence's prompt + max_new_tokens blocks.
- paged_kernel_engine.py is the fastest engine (vectorized slot-mapping K/V writes, and
  decode replayed from CUDA graphs with `cuda_graphs=True`) and the planned base for the
  GRPO rollout engine.
- Before mixed steps became the default (Dec 31), packed batched prefill + admission policy
  (`packed_prefill=True, prefill_batch_tokens=2048, min_admit=max(4, B // 16)`) was the fastest
  configuration and, with CUDA graphs, the default; with `mixed_budget=None` it still runs:
  prompts back to back under a 4D block-diagonal mask (transformers 5.10 ignores position_ids
  packing when a cache is passed, so the mask must be explicit). It runs 1.00x the real prompt
  tokens (left-padded: 2.5x) and gained +14% (B=32) / +28% (B=128) tok/s. Each eager prefill forward
  costs at least ~47 ms, but that is host time only under ~256 tokens; a ~500-token admission is
  ~40 ms of GPU work, which is why prefill CUDA graphs gained little.
  min_admit = max(4, B // 16) (8 at B=128: +6.6% tok/s over 4, lower closed-loop P99 TTFT; 4 at
  B=32, where 8 gave nothing) is fitted to those two measured batch sizes; others are untested.
  paged_kernel_graphs_packed_gqa pins min_admit=4; paged_kernel_graphs_packed_gqa_rule is that
  configuration (the old default); paged_kernel_graphs_packed_gqa_rule_mixed is the current default.
  `SERIAL_EAGER` is the old configuration (padded, serial, no mixed steps), which the benchmark
  variants and older GPU tests start from.
- Decode attention runs through K5 by default (`gqa_attention=True`): one Triton program per
  (sequence, KV head) loads each K/V tile once for its 6 query heads and scores them with
  tensor-core dots (bf16 probabilities, as FlashAttention; error equals bf16 SDPA's). +9.6%
  (B=32) / +15.6% (B=128) tok/s over K3 in the same round. With min_admit = max(4, B // 16) the
  default engine then (separate prefill) was at 75.5% / 85.3% of vLLM shipped, 78% / 83% of vLLM matched (vLLM shipped ran
  2.7% slower at B=128 than on Dec 25, part of the move from 79%)
  (bench_vllm_20261227T062955Z.json). Tried, not shipped:
  CUDA graphs for prefill (+0.2% at B=128 predicted) and fused q/k/v + gate/up GEMMs (measured ~0%).
  K3 (`gqa_attention=False`, in SERIAL_EAGER) stays for comparison. torch.compile was measured
  out: the elementwise kernels it would fuse are 8-11% of the graphed step.
  Batch row count changes bf16 results (an RMSNorm differs for 6 vs 8 rows, presumably its mean), so a
  padded CUDA-graph bucket can differ from eager by a logit ulp; that is not the attention kernel.
- The graphed decode step's host side fills the graph's inputs through pinned NumPy buffers
  (DecodeGraphs.__call__ takes each row's last token as an int), with one sampler sync: +2.51%
  (B=32) / +5.34% (B=128) tok/s over rebuilding them as Python lists (bench_host_ab_20261228T183259Z.json; ids and
  logprobs matched the old path, bench_tests_20261228T182001Z.json). The buffers persist, so padding
  rows are reset to the scratch block every call (tests/test_kernel_engine.py::test_cuda_graph_padding_rows_after_shrink). About 1.9 ms of host work per B=128 step remains (sample,
  bookkeeping loop, append_token; bench_decode_host_20261228T181719Z.json: 23.96 ms lean step, 22.04 ms replay).
- origin/main holds PRs #1-#13. #11: the default at 75.5% / 85.3% of vLLM, prefill CUDA graphs and
  fused GEMMs tried and not shipped (their code is on the unmerged prefill-graphs and
  fused-gemms-tried branches). #12: the lean decode host side, now the only host path. #13: the
  chunked-prefill gate and stage 3a.
- Batch size: since #12 the engine without mixed steps runs 3,150 tok/s at B=128 and 1,321 at B=32 (mean of 3
  reps; P99 TPOT 45.0 / 26.0 ms; in-run prefill 9.7 / 12.9 s, decode step 23.1 / 18.4 ms;
  bench_host_ab_20261228T183259Z.json, variant `_lean`). Ratios to vLLM predate #12 (3,012 and 1,302
  in bench_vllm_20261227T062955Z.json); scheduler.py gets slower as B grows. At B=128 prefill is 36%
  of the run.
- Chunked prefill gate (bench/chunked_prefill_prediction.md): a prompt token costs 33-69 us on a
  decode step (bench_mixed_step_20261228T220704Z.json, T220926Z) against 88 / 117 us in today's
  prefill forwards, so a 256-token budget replays to +12.5-15.3% tok/s at B=128 (throughput gate: go)
  but only -13% P99 TPOT (TPOT gate, 25%: missed). Budget 512 raises P99 TPOT. Replay:
  `python bench/min_admit_sim.py --chunked <mixed_step JSON>`.
- Chunked prefill, stage 3b (`mixed_budget=256`, the default since Dec 31; `mixed_budget=None` and
  the variant `paged_kernel_graphs_packed_gqa_rule` keep the old separate-prefill path): every prompt takes its slot and
  blocks at admission, then rides on graphed decode steps, up to 256 prompt tokens per step FIFO,
  split where the budget ends; chunk attention goes through K6 (paged_attention.paged_prefill_gqa,
  K5 for multi-token causal queries; CPU twin _paged_prefill_torch). +12.1% / +11.0% tok/s at
  B=128 (rule / min_admit=1), +8.8% / +12.0% at B=32, closed-loop P99 TPOT -21.5% at B=128;
  open-loop P99 TPOT -43 to -52% at B=128 (measured with min_admit=1); costs +1.6 GB peak memory,
  startup graph capture ~16 s instead of 3 s at B=128, and a prefill-only pass 35-38% longer (13.0
  vs 9.4 s for 1000 prompts x 1 token; bench_vllm_20261230T201758Z.json)
  (bench_split_20261229T233634Z.json). min_admit=1 is best at B=32 only, so the rule stays. Stage 3a
  (whole prompts only, bench_mixed_20261229T020640Z.json) was replaced by it. vLLM ratio
  of the default: matches vLLM 0.35's throughput at B=128 (101%, within vLLM's 1.1% run-to-run spread)
  and reaches 85% at B=32, on Qwen2.5-1.5B, one L4, greedy, 128-token cap, the same 1000 Dolly prompts
  (bench_vllm_20261230T201758Z.json; the old path 90% / 77%). Never word it as beating vLLM, and
  never state the ratio without those conditions. The vLLM job writes each side as it finishes, so a run cut short keeps
  the sides that finished (the in-flight side is lost if the local client dies); launch it with
  `modal run --detach`.
- Headline (bench_p99, B=32, Poisson, same kernel engine; `paged_kernel_static` = admit only into
  an empty engine): about 1.25x static's throughput at the pre-registered P99 budget (3x unloaded,
  8.5 s; the rule reads 1.29x), which there equals the capacity ratio (733 vs 908 tok/s saturated,
  1.25x closed loop; static sustains ~9 req/s, continuous ~11);
  at every load both sustain (3-9 req/s) static's P99 latency is 1.5-1.8x continuous's. Ratios at
  tighter budgets (1.6-3.0x) are budget-sensitive; don't headline them. engine.static_batch_generate
  is not a fair baseline: it differs in implementation (eager HF, full prompt logits, per-row
  syncs), so ratios against it overstate scheduling.
- Prompt-block sharing is in: `submit_group(prompt, n)` prefills once and forks refcounted
  blocks (+7.4% tok/s, -25% peak KV on 64 GSM8K prompts x 8 samples at B=128).
- GRPO (grpo.py, bench/grpo_run.py, gsm8k.py): LoRA merged in place into the weights the
  engine's CUDA graphs hold (never replace a weight tensor or wrap modules after the graphs are
  captured), token-level clipped PG loss against the engine's logprobs, greedy held-out eval.
  Run with `modal run bench/modal_run.py --job grpo` (checkpoints per step on a Modal volume).

## Hard "do NOT" list
- Do not put a number in the README without a committed raw result behind it.
- Do not weaken a test or tolerance to get to green; fix the code or justify the change.
- Do not swap the model or hardware.
- Do not add scope (Rust rewrite, HTTP server, extra features) without flagging it first.
