"""
Static vs continuous vs paged-gather vs paged-kernel, measured the same way.

Two arrival modes:
  closed: all N requests arrive at t=0 (the original methodology).
  open:   Poisson arrivals at a fixed request rate (requests/s).

Every engine is driven by the harness, not by its own run(): the continuous engines are
stepped with the same _admit -> _decode_step -> _retire sequence their step() uses, and the
harness stamps each request when its first token exists (after _admit) and when it is retired.
One clock, one stamping rule, for every engine. The static baseline takes whatever has
arrived (up to B) whenever it is idle and runs it lockstep to completion; a request's latency
ends when its batch returns (non-streaming), its first token when the batch's prefill ends.

Local smoke run (CPU, tiny):  python bench/ab_benchmark.py
GPU runs go through:          modal run bench/modal_run.py --help
"""
import gc, json, math, os, random, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch

# The original 16 hand-written prompts, kept so the README's old configuration can be re-run.
LEGACY_WORKLOAD = [
    "What is 2+2?",
    "Name the capital of France.",
    "Give me a one-word answer: is the sky blue?",
    "What color is grass? One word.",
    "Reply with just 'yes' or 'no': is water wet?",
    "List three primary colors.",
    "Name two programming languages.",
    "What does CPU stand for?",
    "Explain what a KV cache is in two sentences.",
    "Write a short paragraph about why the sky is blue.",
    "Summarize what an operating system does, briefly.",
    "In a few sentences, what is a hash map?",
    "Describe, step by step and in detail, how a CPU executes one instruction.",
    "Explain the difference between prefill and decode in LLM inference, in detail.",
    "Write a detailed explanation of how virtual memory and page tables work.",
    "Give a thorough, multi-paragraph overview of how TCP establishes a connection.",
]

# Kernel-engine configurations benchmarked as separate engines.
KERNEL_VARIANTS = {
    "paged_kernel": {},
    "paged_kernel_graphs": {"cuda_graphs": True},
    # batched prefill: every request admitted in a step shares prefill forwards
    "paged_kernel_graphs_bp": {"cuda_graphs": True, "prefill_batch_tokens": 8192},
    # ...and admission waits for 4 / 8 free slots so those batches are not size 1
    "paged_kernel_graphs_bp_min4": {"cuda_graphs": True, "prefill_batch_tokens": 8192, "min_admit": 4},
    # packed prefill: each forward runs its prompts unpadded, back to back, under a
    # block-diagonal mask; the budget counts real tokens
    "paged_kernel_graphs_packed": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": 4,
                                   "packed_prefill": True},
    # ...with decode attention through K5 (one program per sequence and KV head)
    "paged_kernel_graphs_packed_gqa": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": 4,
                                       "packed_prefill": True, "gqa_attention": True},
    # the default before mixed steps (separate packed prefill forwards): min_admit None takes
    # default_min_admit(B) (8 at B=128); paged_kernel_graphs_packed_gqa above pins 4, as the results
    # measured with it did
    "paged_kernel_graphs_packed_gqa_rule": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": None,
                                            "packed_prefill": True, "gqa_attention": True},
    # waiting for 8 / 16 free slots before admitting: fewer, larger prefill forwards (each pays a
    # fixed host floor), at the cost of slots idling meanwhile
    # prompts ride on decode steps, up to mixed_budget prompt tokens per step, split where the budget
    # ends (K6; one CUDA graph per batch and chunk bucket). _rule_mixed is the default since Dec 31.
    # _m1 admits whenever a slot frees. Until stage 3b these names ran whole prompts of <= 256
    # tokens only (bench_mixed_20261229T020640Z.json).
    "paged_kernel_graphs_packed_gqa_rule_mixed": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": None,
                                                  "packed_prefill": True, "gqa_attention": True, "mixed_budget": 256},
    "paged_kernel_graphs_packed_gqa_mixed_m1": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": 1,
                                                "packed_prefill": True, "gqa_attention": True, "mixed_budget": 256},
    "paged_kernel_graphs_packed_gqa_mixed_m1_b128": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": 1,
                                                     "packed_prefill": True, "gqa_attention": True, "mixed_budget": 128},
    "paged_kernel_graphs_packed_gqa_mixed_m1_b512": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": 1,
                                                     "packed_prefill": True, "gqa_attention": True, "mixed_budget": 512},
    "paged_kernel_graphs_packed_gqa_min8": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": 8,
                                            "packed_prefill": True, "gqa_attention": True},
    "paged_kernel_graphs_packed_gqa_min16": {"cuda_graphs": True, "prefill_batch_tokens": 2048, "min_admit": 16,
                                             "packed_prefill": True, "gqa_attention": True},
    "paged_kernel_graphs_bp_min8": {"cuda_graphs": True, "prefill_batch_tokens": 8192, "min_admit": 8},
    # same engine, but the G samples of a prompt go in through submit_group: one prefill,
    # shared prompt KV blocks ("share" is a harness flag, not an engine argument)
    "paged_kernel_graphs_bp_min4_shared": {"cuda_graphs": True, "prefill_batch_tokens": 8192,
                                           "min_admit": 4, "share": True},
    # the engine as the GRPO loop runs it: groups sampled at T=1 ("temperature" is a harness
    # flag too); per-token logprobs are computed for every engine, greedy or not
    "paged_kernel_graphs_bp_min4_shared_t1": {"cuda_graphs": True, "prefill_batch_tokens": 8192,
                                              "min_admit": 4, "share": True, "temperature": 1.0},
    # Static batching on the same engine: same kernels, CUDA graphs and batched prefill as
    # paged_kernel_graphs_bp_min4, but a new batch is admitted only once the last one has fully
    # drained, so the policy is the only difference ("static" is a harness flag).
    "paged_kernel_static": {"cuda_graphs": True, "prefill_batch_tokens": 8192, "min_admit": 4, "static": True},
}
HARNESS_FLAGS = ("share", "temperature", "static")   # variant keys the harness acts on, not engine arguments
ENGINES = ("static", "continuous", "paged_gather", *KERNEL_VARIANTS)


def load_prompts(workload, n):
    if workload == "legacy":
        return [LEGACY_WORKLOAD[i % len(LEGACY_WORKLOAD)] for i in range(n)]
    with open(os.path.join(ROOT, "bench", "prompts", f"{workload}.jsonl")) as f:
        prompts = [json.loads(line)["prompt"] for line in f]
    assert n <= len(prompts), f"{workload} has {len(prompts)} prompts, asked for {n}"
    return prompts[:n]


def prompt_ids(prompts):
    """The token ids the engines prefill (same calls as PagedKernelEngine._prompt_ids)."""
    from engine import tok
    def ids(p):
        text = tok.apply_chat_template([{"role": "user", "content": p}],
                                       add_generation_prompt=True, tokenize=False)
        return tok(text)["input_ids"]
    return [ids(p) for p in prompts]


def prompt_token_counts(prompts):
    return [len(i) for i in prompt_ids(prompts)]


def arrivals_for(n, rate, seed):
    if rate is None:
        return [0.0] * n
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def num_blocks_for(prompt_tokens, cap, B):
    # Enough blocks for B sequences at the longest prompt + cap at once, so the paged engines
    # never hit pool exhaustion (their known leak/corruption paths). Checked after each run.
    from kv_cache import BLOCK_SIZE
    return B * math.ceil((max(prompt_tokens) + cap + 1) / BLOCK_SIZE) + 8


def make_engine(name, B, num_blocks):
    if name == "continuous":
        from scheduler import ContinuousBatchingEngine
        return ContinuousBatchingEngine(max_batch_size=B)
    if name == "paged_gather":
        from paged_engine import PagedContinuousBatchingEngine
        return PagedContinuousBatchingEngine(max_batch_size=B, num_blocks=num_blocks)
    if name in KERNEL_VARIANTS:
        from paged_kernel_engine import PagedKernelEngine, SERIAL_EAGER
        # Variants are deltas from the configuration the earlier results were measured with.
        kw = {**SERIAL_EAGER, **{k: v for k, v in KERNEL_VARIANTS[name].items() if k not in HARNESS_FLAGS}}
        return PagedKernelEngine(max_batch_size=B, num_blocks=num_blocks, **kw)
    raise ValueError(name)


def drive_continuous(eng, prompts, arrivals, cap, group_size=1, share=False, temperature=0.0, static=False):
    """prompts/arrivals are per sequence; with group_size G, each run of G consecutive entries
    is one prompt's samples. share=True submits each run as one group (submit_group).
    static=True admits only into an empty engine: each batch runs until its last row finishes."""
    n = len(prompts)
    recs = [{"arrival": a, "first": None, "finish": None, "tokens": 0} for a in arrivals]
    idx_of, seen_done, nxt = {}, 0, 0
    # Where the wall clock goes. Both _admit and _decode_step end in a host sync (.item() /
    # .tolist()) in every engine, so these host timers measure finished GPU work.
    phases = {"admit_s": 0.0, "decode_retire_s": 0.0, "idle_s": 0.0, "steps": 0,
              "admitting_steps": 0, "admitted": 0, "peak_kv_blocks_used": 0}
    kv = getattr(eng, "kv", None)
    t0 = time.perf_counter()

    def stamp():
        nonlocal seen_done
        t = time.perf_counter() - t0
        new_first = 0
        for r in eng.running:
            rec = recs[idx_of[r.id]]
            if rec["first"] is None:
                rec["first"] = t
                new_first += 1
        for r in eng.completed[seen_done:]:
            rec = recs[idx_of[r.id]]
            if rec["first"] is None:
                rec["first"] = t
                new_first += 1
            rec["finish"], rec["tokens"] = t, len(r.output_ids)
        seen_done = len(eng.completed)
        return new_first

    # prompts admitted into a mixed-step engine but not yet prefilled hold slots too
    pending = lambda: getattr(eng, "pending", ())
    while nxt < n or eng.waiting or eng.running or pending():
        now = time.perf_counter() - t0
        while nxt < n and arrivals[nxt] <= now:
            if share and group_size > 1:
                sampling = {"temperature": temperature, "seed": nxt} if temperature else {}
                for j, r in enumerate(eng.submit_group(prompts[nxt], group_size, max_new_tokens=cap, **sampling)):
                    idx_of[r.id] = nxt + j
                nxt += group_size
            else:
                sampling = {"temperature": temperature, "seed": nxt} if temperature else {}
                idx_of[eng.submit(prompts[nxt], max_new_tokens=cap, **sampling).id] = nxt
                nxt += 1
        if not eng.waiting and not eng.running and not pending():
            t = time.perf_counter()
            time.sleep(max(0.0, arrivals[nxt] - now))
            phases["idle_s"] += time.perf_counter() - t
            continue
        t = time.perf_counter()
        if not (static and (eng.running or pending())):
            eng._admit()
        admitted = stamp()
        t1 = time.perf_counter()
        eng._decode_step()
        if kv is not None:
            # after decode, before retire: the step's new blocks are held and nothing is freed yet
            used = kv.allocator.num_blocks - kv.allocator.num_free()
            phases["peak_kv_blocks_used"] = max(phases["peak_kv_blocks_used"], used)
        eng._retire()
        # prompts that rode on this step's decode got their first token here
        admitted += stamp()
        phases["admit_s"] += t1 - t
        phases["decode_retire_s"] += time.perf_counter() - t1
        phases["steps"] += 1
        phases["admitting_steps"] += admitted > 0
        phases["admitted"] += admitted
    log = getattr(eng, "prefill_log", None)
    if log:
        phases["prefill_tokens_run"] = sum(x[0] for x in log)
        phases["prefill_tokens_real"] = sum(x[1] for x in log)
        phases["prefill_forwards"] = [list(x) for x in log]
    mixed = getattr(eng, "mixed_log", None)
    if mixed:
        # prompts that rode on decode steps: their prefill is inside decode_retire_s
        phases["mixed_steps"] = [list(x) for x in mixed]
    return recs, phases


def drive_static(prompts, arrivals, cap, B):
    from engine import static_batch_generate
    n = len(prompts)
    recs = [{"arrival": a, "first": None, "finish": None, "tokens": 0} for a in arrivals]
    queue, nxt = [], 0
    t0 = time.perf_counter()
    while nxt < n or queue:
        now = time.perf_counter() - t0
        while nxt < n and arrivals[nxt] <= now:
            queue.append(nxt)
            nxt += 1
        if not queue:
            time.sleep(max(0.0, arrivals[nxt] - now))
            continue
        batch, queue = queue[:B], queue[B:]
        start = time.perf_counter() - t0
        out = static_batch_generate([prompts[i] for i in batch], max_new_tokens=cap)
        end = time.perf_counter() - t0
        for j, i in enumerate(batch):
            recs[i].update(first=start + out["ttft_s"], finish=end, tokens=len(out["output_ids"][j]))
    return recs


def pct(xs):
    a = np.asarray(xs, dtype=float)
    return {"p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def summarize(recs):
    errors = sum(1 for r in recs if r["finish"] is None or r["tokens"] < 1)
    assert errors == 0, f"{errors} requests never finished or produced no tokens"
    span = max(r["finish"] for r in recs) - min(r["arrival"] for r in recs)
    total = sum(r["tokens"] for r in recs)
    tpot = [(r["finish"] - r["first"]) / (r["tokens"] - 1) for r in recs if r["tokens"] > 1]
    return {
        "requests": len(recs), "errors": errors, "output_tokens": total,
        "span_s": span, "throughput_tok_s": total / span, "throughput_req_s": len(recs) / span,
        "ttft_s": pct([r["first"] - r["arrival"] for r in recs]),
        "latency_s": pct([r["finish"] - r["arrival"] for r in recs]),
        "tpot_s": pct(tpot) if tpot else None,
        "output_tokens_per_request": pct([r["tokens"] for r in recs]),
    }


def run_one(engine, prompts, prompt_tokens, arrivals, cap, B, num_blocks, group_size=1):
    """One measured run of one engine. Returns raw records plus summary."""
    if torch.cuda.is_available():
        # Start every run from an empty allocator cache. Engines run interleaved, and memory
        # the previous one freed (CUDA-graph pools in particular) can sit in the cache in
        # fragments, so static's ~9 GB prefill-logits allocation hit OOM at 9 GB "reserved but
        # unallocated" (bench_closed run on 2026-12-18 05:5x UTC, not committed).
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    extra = {}
    if engine == "static":
        recs = drive_static(prompts, arrivals, cap, B)
    else:
        t_setup = time.perf_counter()
        eng = make_engine(engine, B, num_blocks)
        extra["engine_setup_s"] = time.perf_counter() - t_setup   # includes graph capture
        free0 = eng.kv.allocator.num_free() if hasattr(eng, "kv") else None
        flags = KERNEL_VARIANTS.get(engine, {})
        recs, extra["phases"] = drive_continuous(eng, prompts, arrivals, cap, group_size,
                                                 flags.get("share", False), flags.get("temperature", 0.0),
                                                 flags.get("static", False))
        if free0 is not None:
            free = eng.kv.allocator.num_free()
            assert free == free0, f"{engine} leaked {free0 - free} KV blocks"
            extra["kv_blocks_free_after"] = free
        if getattr(eng, "timers", False):
            extra["engine_timers_s"] = {"prefill": eng.t_prefill, "decode_fwd": eng.t_decode_fwd,
                                        "cache_mgmt": eng.t_cache_mgmt}
    for r, p in zip(recs, prompt_tokens):
        r["prompt_tokens"] = p
    summary = summarize(recs)
    summary["peak_mem_mb"] = (torch.cuda.max_memory_allocated() / 1e6
                              if torch.cuda.is_available() else None)
    return {"records": recs, "summary": summary, **extra}


def bench(workload, n, B, cap, engines, reps, rates=(None,), seed=0, warmup=True, group_size=1):
    """Run every (rate, rep, engine) combination, engines interleaved within each rep so
    warmup and drift favor none. rate=None is closed loop. n is the number of prompts; with
    group_size G each prompt is generated G times (n * G sequences), as in GRPO rollouts."""
    G = group_size
    uniq = load_prompts(workload, n)
    uniq_toks = prompt_token_counts(uniq)
    prompts = [p for p in uniq for _ in range(G)]
    ptoks = [t for t in uniq_toks for _ in range(G)]
    num_blocks = num_blocks_for(ptoks, cap, B)
    if warmup:  # CUDA init, cuBLAS/Triton compilation, allocator growth: not charged to rep 0
        w = B - B % G
        for e in engines:
            run_one(e, prompts[:w], ptoks[:w], [0.0] * w, 8, B, num_blocks, G)
    runs = []
    for rate in rates:
        for rep in range(reps):
            arrivals = [a for a in arrivals_for(n, rate, seed + rep) for _ in range(G)]
            for e in engines:
                t = time.perf_counter()
                res = run_one(e, prompts, ptoks, arrivals, cap, B, num_blocks, G)
                s = res["summary"]
                print(f"[{workload} n={n} B={B} cap={cap} rate={rate} rep={rep}] {e:>12}: "
                      f"{s['throughput_tok_s']:.1f} tok/s, lat p50/p99 "
                      f"{s['latency_s']['p50']:.2f}/{s['latency_s']['p99']:.2f}s, "
                      f"ttft p99 {s['ttft_s']['p99']:.2f}s ({time.perf_counter() - t:.0f}s)",
                      flush=True)
                runs.append({"engine": e, "mode": "closed" if rate is None else "open",
                             "rate_req_s": rate, "rep": rep, "arrival_seed": seed + rep, **res})
    config = {"workload": workload, "n": n, "max_batch_size": B, "max_new_tokens": cap,
              "engines": list(engines), "reps": reps, "rates_req_s": list(rates), "seed": seed,
              "num_blocks": num_blocks, "kv_block_size": 16, "warmup": warmup,
              "group_size": G, "sequences": n * G,
              "dtype": "bfloat16" if torch.cuda.is_available() else "float32",
              "temperature": {e: KERNEL_VARIANTS.get(e, {}).get("temperature", 0.0) for e in engines}}
    return {"config": config, "runs": runs}


if __name__ == "__main__":
    # CPU smoke run: validates the harness end to end. Numbers are meaningless on CPU.
    out = bench("legacy", n=6, B=3, cap=8, engines=("static", "continuous", "paged_gather"),
                reps=1, rates=(None, 2.0), warmup=False)
    print(json.dumps([{k: r[k] for k in ("engine", "mode", "rate_req_s")} |
                      {"tok_s": round(r["summary"]["throughput_tok_s"], 1)} for r in out["runs"]]))
