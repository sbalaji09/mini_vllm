"""
Where does a PagedKernelEngine decode step (and a prefill) spend its time?

Run on GPU via:  modal run bench/modal_run.py --job profile

Engine code is not edited. Three functions the engine looks up as module globals at call
time (paged_decode_batched, _block_tables_tensor, scatter_prompt) are rebound here to the
same functions wrapped in torch.profiler.record_function. Inline code (the per-row scatter in
decode_logits, the .item() calls) is attributed from the profiler's Python stacks by the
source line each op came from. Profiling slows the host, so attribution is reported as
shares of the profiled step, and the absolute step time comes from separate unprofiled runs.
"""
import base64, gzip, linecache, os, statistics, sys, tempfile, time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

import torch
from torch.profiler import ProfilerActivity, profile, record_function

REGIONS = {"paged_decode_batched": "triton attention kernel (launch)",
           "_block_tables_tensor": "block-table construction",
           "scatter_prompt": "python scatter (prefill: scatter_prompt)"}


def _wrap(module):
    for fn_name, label in REGIONS.items():
        fn = getattr(module, fn_name)
        def wrapped(*a, _fn=fn, _label=label, **k):
            with record_function(_label):
                return _fn(*a, **k)
        setattr(module, fn_name, wrapped)


ENGINE_FILES = ("paged_kernel_engine.py", "kv_cache.py", "engine.py", "paged_attention.py")
# Most specific first, so the answer doesn't depend on whether stacks list innermost or
# outermost frames first.
FUNC_PRIORITY = ("decode_logits", "scatter_prompt", "scatter_token", "_block_tables_tensor",
                 "_decode_step", "_admit")


def _repo_frame(evt):
    found = []
    for frame in evt.stack or []:
        loc, _, func = frame.partition("): ")
        path, _, line = loc.rpartition("(")
        if os.path.basename(path) in ENGINE_FILES and line.isdigit():
            found.append((path, int(line), func.strip()))
    if not found:
        return None, None
    rank = lambda f: FUNC_PRIORITY.index(f[2]) if f[2] in FUNC_PRIORITY else len(FUNC_PRIORITY)
    path, line, _ = min(found, key=rank)
    return path, line


def _category(evt):
    if evt.name in REGIONS.values():
        return evt.name
    path, line = _repo_frame(evt)
    if path is None:
        return "other (no repo frame)"
    text = linecache.getline(path, line)
    if ".item()" in text:
        return ".item() syncs"
    if "k_pool[i][" in text or "v_pool[i][" in text:
        return "python scatter (decode: per-row K/V write)"
    if "positions =" in text or "seq_lens =" in text:
        return "step metadata (positions, seq_lens)"
    if path.endswith("paged_kernel_engine.py") and "model(" in text:
        return "HF prefill forward"
    if path.endswith("paged_kernel_engine.py"):
        return "other model compute (projections, RoPE, norms, MLP, lm_head)"
    return f"other ({os.path.basename(path)}:{line})"


def _breakdown(prof, wall_s):
    events = prof.events()
    cpu = defaultdict(float)
    for evt in events:
        if evt.device_type == torch.autograd.DeviceType.CPU and evt.cpu_parent is None:
            cpu[_category(evt)] += evt.cpu_time_total / 1e6
    # Device-side kernels: newer torch lists them as CUDA-typed events; older ones hang them
    # off the launching CPU op as Kernel(name, device, duration).
    kernels = [(e.name, e.time_range.elapsed_us()) for e in events
               if e.device_type == torch.autograd.DeviceType.CUDA]
    if not kernels:
        kernels = [(k.name, k.duration) for e in events for k in getattr(e, "kernels", [])]
    gpu = defaultdict(float)
    for name, us in kernels:
        low = name.lower()
        key = ("triton paged attention" if "paged_decode_batched" in name
               else "copy/index/fill kernels (scatter, metadata)"
               if any(s in low for s in ("copy", "memcpy", "memset", "index", "fill", "scatter"))
               else "other model kernels (GEMM, norms, activations, RoPE)")
        gpu[key] += us / 1e6
    cpu["python outside torch ops (interpreter, list/table bookkeeping)"] = max(0.0, wall_s - sum(cpu.values()))
    rnd = lambda d: {k: round(v * 1e3, 3) for k, v in sorted(d.items(), key=lambda kv: -kv[1])}
    try:
        table = prof.key_averages().table(sort_by="device_time_total", row_limit=25)
    except Exception:
        table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=25)
    return {"profiled_wall_ms": round(wall_s * 1e3, 3), "host_ms_by_category": rnd(cpu),
            "gpu_ms_by_kernel_class": rnd(gpu), "gpu_busy_ms": round(sum(gpu.values()) * 1e3, 3),
            "gpu_kernel_launches": len(kernels), "key_averages_table": table}


def _trace_b64(prof):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    prof.export_chrome_trace(path)
    with open(path, "rb") as f:
        return base64.b64encode(gzip.compress(f.read())).decode()


def _timed(fn, iters):
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return {"median_ms": round(statistics.median(ts) * 1e3, 3),
            "min_ms": round(min(ts) * 1e3, 3), "max_ms": round(max(ts) * 1e3, 3), "iters": iters}


def run(B=32, workload="dolly15k"):
    import ab_benchmark as ab
    import paged_kernel_engine as pke
    from scheduler import ContinuousBatchingEngine
    _wrap(pke)
    prompts = ab.load_prompts(workload, 200)[:B]
    big = 10_000  # max_new_tokens high enough that no row finishes by the cap while profiling

    # decode: B rows in flight, no retire, so every timed step sees the same R
    eng = pke.PagedKernelEngine(max_batch_size=B, num_blocks=B * 200)
    for p in prompts:
        eng.submit(p, max_new_tokens=big)
    eng._admit()
    for _ in range(5):
        eng._decode_step()
    clean = _timed(eng._decode_step, 30)
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=acts, with_stack=True) as prof:
        torch.cuda.synchronize(); t = time.perf_counter()
        eng._decode_step()
        torch.cuda.synchronize(); wall = time.perf_counter() - t
    decode = {"rows": len(eng.running), "unprofiled_step": clean, **_breakdown(prof, wall)}
    decode_trace = _trace_b64(prof)

    # same batch through scheduler.py (HF SDPA, contiguous cache): context for the step time
    ref = ContinuousBatchingEngine(max_batch_size=B)
    for p in prompts:
        ref.submit(p, max_new_tokens=big)
    ref._admit()
    for _ in range(5):
        ref._decode_step()
    scheduler_step = _timed(ref._decode_step, 30)
    del ref

    # prefill: one request admitted into an empty engine; median-length and longest prompts
    ptoks = ab.prompt_token_counts(prompts)
    order = sorted(range(B), key=lambda i: ptoks[i])
    prefill = {}
    for label, i in (("median_prompt", order[B // 2]), ("longest_prompt", order[-1])):
        def admit_one():
            e = pke.PagedKernelEngine(max_batch_size=1, num_blocks=200)
            e.submit(prompts[i], max_new_tokens=big)
            e._admit()
        admit_one()
        clean_p = _timed(admit_one, 10)
        with profile(activities=acts, with_stack=True) as pp:
            torch.cuda.synchronize(); t = time.perf_counter()
            admit_one()
            torch.cuda.synchronize(); wall = time.perf_counter() - t
        prefill[label] = {"prompt_tokens": ptoks[i], "unprofiled_admit": clean_p, **_breakdown(pp, wall)}
    return {"config": {"B": B, "workload": workload, "dtype": "bfloat16"},
            "decode_step": decode, "scheduler_decode_step_same_batch": scheduler_step,
            "prefill": prefill, "decode_trace_gz_b64": decode_trace}
