"""
Real vLLM as a baseline for the kernel engine. Nothing here is part of the engine: no engine
module imports vLLM, and this file runs only in its own Modal image (modal_run.py's
vllm_image, vLLM pinned there), driven by `modal run bench/modal_run.py --job vllm`.

Same workload and clock as ab_benchmark.bench(): the exact token ids the harness builds, bf16,
greedy, the same max_new_tokens, all requests submitted at t=0, timed from submission to the
last finish, after a warm-up pass (engine load, torch.compile and CUDA-graph capture are not
timed). Each request is streamed, and its first token and finish are stamped on arrival, as
the harness stamps the engine's.
"""
import asyncio, time

from ab_benchmark import num_blocks_for, summarize

VLLM_VERSION = "0.35.0"   # must match modal_run.py's vllm_image pin; checked at run time
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# The same per-token work as the kernel engine, which returns the sampled token's fp32 logprob
# every step and never detokenizes. logprobs=0 is that: the sampled token's logprob, no top-k.
SAMPLING = dict(temperature=0.0, logprobs=0, detokenize=False)


def engine_args(name, B, num_blocks):
    """shipped: vLLM's defaults (prefix caching, chunked prefill, CUDA graphs, its own memory
    fraction) except max_num_seqs. matched: no prefix caching, and the KV pool capped to the
    kernel engine's block count, so neither side can batch more because it holds more memory.
    max_model_len=2048 is the kernel engine's max_seq_len; vLLM refuses to start when one
    request at its default 32768 would not fit the capped pool."""
    args = dict(model=MODEL, dtype="bfloat16", max_num_seqs=B, seed=0)
    if name == "vllm_matched":
        args.update(enable_prefix_caching=False, block_size=16, num_gpu_blocks_override=num_blocks,
                    max_model_len=2048)
    return args


def _metrics():
    """vLLM's own Prometheus counters, summed over label sets: {name: value} for counters,
    {name: (count, sum)} for histograms."""
    from vllm.v1.metrics.reader import Counter, Histogram, get_metrics_snapshot
    out = {}
    for m in get_metrics_snapshot():
        if isinstance(m, Counter):
            out[m.name] = out.get(m.name, 0) + m.value
        elif isinstance(m, Histogram):
            c, s = out.get(m.name, (0, 0.0))
            out[m.name] = (c + m.count, s + m.sum)
    return out


def _stats_delta(before, after):
    def d(k):
        a, b = after.get(k, 0), before.get(k, 0)
        return tuple(x - y for x, y in zip(a, b)) if isinstance(a, tuple) else a - b
    steps, step_tokens = d("vllm:iteration_tokens_total")
    return {"engine_steps": steps, "step_tokens": step_tokens,
            "prompt_tokens": d("vllm:prompt_tokens"), "prompt_tokens_cached": d("vllm:prompt_tokens_cached"),
            "generation_tokens": d("vllm:generation_tokens"), "preemptions": d("vllm:num_preemptions")}


def _device_mem_mb():
    # The model runs in vLLM's engine-core process, so the driver's view of the whole device,
    # read after a pass, is the only memory number this process can read. Not comparable to the
    # engine's torch.cuda.max_memory_allocated().
    import pynvml
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).used / 1e6


async def _pass(llm, ids, cap, tag):
    """All requests at t=0; returns harness-shaped records."""
    from vllm import SamplingParams, TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    sp = SamplingParams(**SAMPLING, max_tokens=cap, output_kind=RequestOutputKind.DELTA)
    recs = [{"arrival": 0.0, "first": None, "finish": None, "tokens": 0, "logprobs": 0,
             "prompt_tokens": len(p), "finish_reason": None} for p in ids]
    t0 = time.perf_counter()

    async def one(i):
        rec = recs[i]
        async for out in llm.generate(TokensPrompt(prompt_token_ids=ids[i]), sp, request_id=f"{tag}-{i}"):
            t = time.perf_counter() - t0
            if out.prompt_token_ids is not None:
                assert len(out.prompt_token_ids) == len(ids[i]), f"request {i}: vLLM saw a different prompt"
            n = len(out.outputs[0].token_ids)
            if n and rec["first"] is None:
                rec["first"] = t
            rec["tokens"] += n
            rec["logprobs"] += len(out.outputs[0].logprobs or [])
            if out.finished:
                rec["finish"], rec["finish_reason"] = t, out.outputs[0].finish_reason

    await asyncio.gather(*(one(i) for i in range(len(ids))))
    short = [i for i, r in enumerate(recs) if r["logprobs"] != r["tokens"]]
    assert not short, f"{len(short)} requests got fewer logprobs than tokens, e.g. {recs[short[0]]}"
    return recs


async def _run_config(name, B, specs, ids):
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM
    assert vllm.__version__ == VLLM_VERSION, vllm.__version__
    ptoks = [len(p) for p in ids]
    num_blocks = num_blocks_for(ptoks, max(s["cap"] for s in specs), B)
    args = engine_args(name, B, num_blocks)
    t = time.perf_counter()
    # LLM_CLASS: the batching defaults vLLM's offline LLM(...) gets (8192 batched tokens on a 24 GB GPU)
    llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**args), usage_context=UsageContext.LLM_CLASS)
    setup_s = time.perf_counter() - t
    cc = llm.vllm_config
    resolved = {"max_num_batched_tokens": cc.scheduler_config.max_num_batched_tokens,
                "enable_chunked_prefill": cc.scheduler_config.enable_chunked_prefill,
                "enable_prefix_caching": cc.cache_config.enable_prefix_caching,
                "block_size": cc.cache_config.block_size,
                "num_gpu_blocks": cc.cache_config.num_gpu_blocks,
                "gpu_memory_utilization": cc.cache_config.gpu_memory_utilization,
                "cudagraph_mode": str(cc.compilation_config.cudagraph_mode),
                "compilation_mode": str(cc.compilation_config.mode),
                "max_model_len": cc.model_config.max_model_len}
    out = []
    try:
        await _pass(llm, ids[:B], 8, "warmup")   # same warm-up as ab_benchmark.bench()
        for s in specs:
            for rep in range(s["reps"]):
                # every rep starts cold, as each kernel-engine rep builds a fresh pool
                await llm.reset_prefix_cache()
                before = _metrics()
                recs = await _pass(llm, ids, s["cap"], f"{s['cap']}-{rep}")
                summary = summarize(recs)
                summary["peak_mem_mb"] = _device_mem_mb()
                stats = _stats_delta(before, _metrics())
                print(f"[vllm B={B} cap={s['cap']} rep={rep}] {name}: {summary['throughput_tok_s']:.1f} tok/s, "
                      f"{stats['engine_steps']} steps", flush=True)
                out.append((s, {"engine": name, "mode": "closed", "rate_req_s": None, "rep": rep,
                                "arrival_seed": None, "records": recs, "summary": summary,
                                "engine_setup_s": setup_s, "vllm_stats": stats}))
    finally:
        llm.shutdown()
    return {"args": args, "sampling": SAMPLING, "resolved": resolved}, out


def combine(parts):
    """run() results for one configuration each (one container each, each carrying its env and
    container_s), merged into the one result run() would return for all of them: per spec, the
    runs in part order; settings of every part; the first part's env; container_s summed."""
    return {"version": parts[0]["version"], "env": parts[0]["env"],
            "settings": {k: v for p in parts for k, v in p["settings"].items()},
            "runs": [[r for p in parts for r in p["runs"][i]] for i in range(len(parts[0]["runs"]))],
            "container_s": sum(p["container_s"] for p in parts)}


def run(specs, ids, configs=("vllm_shipped", "vllm_matched")):
    """specs: ab_benchmark.bench() kwargs (only B, cap, reps are read); ids: the harness's
    prompt token ids. Returns, per spec index, the vLLM runs and the settings that made them."""
    import vllm
    runs = [[] for _ in specs]
    settings = {}
    for B in sorted({s["B"] for s in specs}):
        mine = [s for s in specs if s["B"] == B]
        for name in configs:
            cfg, out = asyncio.run(_run_config(name, B, mine, ids))
            settings[f"{name}_B{B}"] = cfg
            for s, r in out:
                runs[specs.index(s)].append(r)
    return {"version": vllm.__version__, "settings": settings, "runs": runs}
