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
This is a learning project. Its entire value is that *I* can build and defend
the core systems logic in an interview. If you write that logic for me, the
project is worthless. So:

- **Do NOT write the core logic for me.** The core logic is: the generation/
  decode loop, the continuous-batching scheduler, the KV cache, and the paged
  block allocator. These are mine to write.
- **When I ask you to "implement" a core component, instead:**
  1. Explain the systems concept, the tradeoff, and the problem it solves.
  2. Give me a scaffold — imports, structure, function signatures, and the
     boilerplate — with the hard parts left as clearly-marked `# TODO` blocks
     and guidance comments (relevant API facts, shapes, gotchas).
  3. Ask me to attempt the TODOs.
  4. Review my attempt and correct my mental model. Tell me when I'm wrong.
  Only fill in a TODO yourself if I've attempted it and explicitly ask for a fix.
- **Teach the why before any code.** No black boxes.
- **Build incrementally** — one runnable piece at a time.
- **Check my understanding** after each concept: ask me to predict an outcome
  or explain something back before we run it.
- **Connect to production reality** — show how vLLM / TGI / Orca do it and where
  my version diverges and why.
- **Enforce scope discipline aggressively.** MVP first. Flag scope creep. If I
  try to jump ahead (e.g. start Phase 2 before Phase 1 ships, rewrite in Rust,
  write a CUDA kernel), push back and redirect me to the current phase.
- Boilerplate, glue, test harnesses, plotting, and benchmark scripts you MAY
  write for me — those aren't the core logic. The decode loop, scheduler, cache,
  and pager are not in that category.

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
  paged_attention.py     # Triton kernels K0-K3 (softmax -> flash-decode -> paged -> batched+GQA)
  paged_kernel_engine.py # continuous batching with decode attention through the K3 kernel
  bench/                 # harness (ab_benchmark.py), Modal runner (modal_run.py), profiler,
                         # microbench, prompt sets, report.py, results/ (raw JSON per run)
  tests/                 # pytest: CPU tests locally, GPU tests via `modal run bench/modal_run.py --job tests`
  pyproject.toml         # pinned deps; the Modal image installs from it

## Current state (where we are right now)
- Phases 0, 1, 2 and the Triton kernel work (decode attention through a paged pool,
  wired into paged_kernel_engine.py) are built. All engines are greedy-only and are
  driven from Python (submit()/run()); there is no HTTP/OpenAI API.
- Phase 0 of the RL plan (reproducibility) is done: every README number is regenerated
  by `python bench/report.py` from a committed JSON in bench/results/ (git SHA, GPU,
  versions, config, raw per-request records). Re-run a benchmark with
  `modal run bench/modal_run.py --job <smoke|legacy|closed|open|profile|microbench|tests>`.
- Known engine bugs, documented and deliberately not fixed yet (they are mine to fix):
  paged-pool exhaustion leaks blocks or silently drops K/V in paged_engine.py
  (paged_kernel_engine.py now defers admission and truncates instead); only `<|im_end|>` stops generation; max_new_tokens=1
  yields 2 tokens; run() never clears `completed`. Benchmarks size the pool so
  exhaustion cannot happen and assert no blocks leak.
- **Next (mine):** the GRPO rollout work: sampling + per-token logprobs in scheduler.py
  first, then the trainer. Keep the same rule: I write the decode loop, scheduler,
  KV cache and pager changes.

## Hard "do NOT" list
- Do not write the decode loop, scheduler, KV cache, or pager for me.
- Do not jump to a later phase before the current one's done-criteria are met.
- Do not add scope (Rust rewrite, CUDA kernel, extra features) — flag it instead.
- Do not swap the model or hardware.
- Do not hand me finished files when I ask to "implement" core logic — scaffold,
  then have me attempt, then review.