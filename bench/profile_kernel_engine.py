"""
Where does a PagedKernelEngine decode step (and a prefill) spend its time?

Run on GPU via:  modal run bench/modal_run.py --job profile

Engine code is not edited. Three functions the engine looks up as module globals at call
time (paged_decode_batched, _block_tables_tensor, scatter_prompt) are rebound here to the
same functions wrapped in torch.profiler.record_function, so they show up as their own frames.
Time is attributed from the profiler's Python call tree (see attribute()). Profiling slows the
host about 2x, so the absolute step time comes from separate unprofiled runs and each
category's profiled share is scaled to it. Run attribute() on a committed trace to re-check.
"""
import base64, bisect, gzip, json, os, statistics, sys, tempfile, time
from collections import Counter, defaultdict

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


# Attribution walks the Python call tree in the exported trace (python_function events carry
# "Python id" / "Python parent id"). Every node's exclusive time goes to one category, so the
# categories add up to the root call exactly. A node inside a CONTAINER is classified by its
# own name; a node inside anything else inherits its parent's category.
CONTAINERS = {
    "decode_logits": "decode_logits inline: K/V slot writes, residual adds, reshapes",
    "_decode_step": "step bookkeeping (cat, argmax, append_token, Python loop)",
    "_admit": "admit bookkeeping (argmax, list appends)",
}
RULES = [  # (substring of the frame name, category), first match wins
    ("paged_decode_batched", "triton attention kernel (launch path)"),
    ("_block_tables_tensor", "block-table construction"),
    ("scatter_prompt", "python scatter (prefill: scatter_prompt)"),
    ("scatter_token", "python scatter (prefill: scatter_prompt)"),
    ("kv_cache.py(56): physical", "decode_logits inline: K/V slot writes, residual adds, reshapes"),
    ("built-in method item", ".item() syncs"),
    ("torch/autograd/profiler.py", "profiler instrumentation"),
    ("_record_function", "profiler instrumentation"),
    ("profile_kernel_engine.py", "profiler instrumentation"),
    ("built-in method tensor", "step metadata (positions, seq_lens tensors)"),
    ("transformers/tokenization", "tokenizer calls (chat template, tokenize, tok.eos_token_id lookups)"),
    ("_call_impl", "model compute, host side (projections, RoPE, norms, MLP, lm_head)"),
    ("apply_rotary_pos_emb", "model compute, host side (projections, RoPE, norms, MLP, lm_head)"),
    ("nn.Module:", "model compute, host side (projections, RoPE, norms, MLP, lm_head)"),
]
PREFILL_FORWARD = "HF prefill forward (model(...))"
# Frames that only wrap a call: their own time is booked as below, their children are
# classified as if the wrapper were not there.
TRANSPARENT = {"decorate_context": None,  # torch.no_grad decorator: booked to the parent
               "profile_kernel_engine.py": "profiler instrumentation"}


def _classify(name, ctx_cat, ctx_open, in_admit):
    """-> (category for this frame's own time, category its children see, children open?)"""
    for key, cat in CONTAINERS.items():
        if name.endswith(": " + key):
            return cat, cat, True
    for key, own in TRANSPARENT.items():
        if key in name:
            return own or ctx_cat, ctx_cat, ctx_open
    if not ctx_open:
        return ctx_cat, ctx_cat, False
    for key, cat in RULES:
        if key in name:
            if in_admit and cat.startswith("model compute"):
                cat = PREFILL_FORWARD
            return cat, cat, False
    return ctx_cat, ctx_cat, ctx_open


def attribute(events, root_suffix):
    """Exclusive host ms per category under the first python frame ending in root_suffix, plus
    GPU kernel ms per category (kernel -> launching runtime/driver call -> enclosing frame)."""
    py = [e for e in events if e.get("cat") == "python_function"]
    root = next(e for e in py if e["name"].endswith(root_suffix))
    r0, r1 = root["ts"], root["ts"] + root["dur"]
    inside = [e for e in py if e["tid"] == root["tid"] and r0 <= e["ts"] and e["ts"] + e["dur"] <= r1]
    kids = defaultdict(list)
    for e in inside:
        kids[e["args"].get("Python parent id")].append(e)
    in_admit = root_suffix.endswith("_admit")
    own, _, _ = _classify(root["name"], "other", True, in_admit)
    host, cat_of = defaultdict(float), {}
    stack = [(root, own, own, True)]
    while stack:
        node, own_cat, ctx_cat, ctx_open = stack.pop()
        nid = node["args"]["Python id"]
        cat_of[nid] = own_cat
        children = kids.get(nid, [])
        host[own_cat] += (node["dur"] - sum(c["dur"] for c in children)) / 1e3
        for c in children:
            stack.append((c, *_classify(c["name"], ctx_cat, ctx_open, in_admit)))
    # GPU: map each kernel to the deepest python frame enclosing its launch call
    launches = {e["args"]["correlation"]: e for e in events
                if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})
                and r0 <= e["ts"] <= r1}
    frames = sorted(inside, key=lambda e: (e["ts"], -e["dur"]))
    starts = [f["ts"] for f in frames]
    gpu, n_kernels = defaultdict(float), 0
    for k in (e for e in events if e.get("cat") == "kernel"):
        launch = launches.get(k.get("args", {}).get("correlation"))
        if launch is None:
            continue
        n_kernels += 1
        deepest = None
        for f in frames[:bisect.bisect_right(starts, launch["ts"])]:
            if f["ts"] + f["dur"] >= launch["ts"] and (deepest is None or f["ts"] >= deepest["ts"]):
                deepest = f
        cat = cat_of.get(deepest["args"]["Python id"], "other") if deepest else "other"
        if "paged_decode_batched" in k["name"]:
            cat = "triton attention kernel (launch path)"
        gpu[cat] += k["dur"] / 1e3
    # Evidence for what each category is doing: its most frequent ATen ops.
    ops = defaultdict(Counter)
    for o in (e for e in events if e.get("cat") == "cpu_op" and r0 <= e["ts"] <= r1):
        deepest = None
        for f in frames[:bisect.bisect_right(starts, o["ts"])]:
            if f["ts"] + f["dur"] >= o["ts"] and (deepest is None or f["ts"] >= deepest["ts"]):
                deepest = f
        if deepest:
            ops[cat_of.get(deepest["args"]["Python id"], "other")][o["name"]] += 1
    rnd = lambda d: {c: round(v, 3) for c, v in sorted(d.items(), key=lambda kv: -kv[1])}
    return {"root_ms": round(root["dur"] / 1e3, 3), "host_ms_exclusive": rnd(host),
            "gpu_kernel_ms": rnd(gpu), "gpu_busy_ms": round(sum(gpu.values()), 3),
            "kernels": n_kernels,
            "top_aten_ops_by_category": {c: dict(cnt.most_common(4)) for c, cnt in ops.items()}}


def _export(prof):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    prof.export_chrome_trace(path)
    with open(path, "rb") as f:
        return base64.b64encode(gzip.compress(f.read())).decode()


ROOTS = {"decode_step": ": _decode_step", "prefill_median_prompt": ": _admit",
         "prefill_longest_prompt": ": _admit"}


def attach_attribution(profile, traces):
    """Fill in the call-tree attribution from the traces. Runs locally after the GPU job, so
    the L4 isn't billed while Python walks the trace."""
    blocks = {"decode_step": profile["decode_step"], **{f"prefill_{k}": v for k, v in profile["prefill"].items()}}
    for label, block in blocks.items():
        events = json.loads(gzip.decompress(base64.b64decode(traces[label])))["traceEvents"]
        attr = attribute(events, ROOTS[label])
        unprofiled = block.get("unprofiled_step", block.get("unprofiled_admit"))["median_ms"]
        block["profiled"] = attr
        block["host_ms_scaled_to_unprofiled"] = _scaled(attr, unprofiled)


def _scaled(attr, unprofiled_ms):
    """Profiling inflates host time; scale each host share to the unprofiled duration."""
    tot = sum(attr["host_ms_exclusive"].values())
    return {c: round(unprofiled_ms * v / tot, 2) for c, v in attr["host_ms_exclusive"].items()
            if c != "profiler instrumentation"}


def _timed(fn, iters, setup=lambda: None):
    ts = []
    for _ in range(iters):
        arg = setup()
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn(arg)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return {"median_ms": round(statistics.median(ts) * 1e3, 3),
            "min_ms": round(min(ts) * 1e3, 3), "max_ms": round(max(ts) * 1e3, 3), "iters": iters}


def _profiled(fn, arg):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as prof:
        fn(arg)
        torch.cuda.synchronize()
    return _export(prof)


def run(B=32, workload="dolly15k"):
    import ab_benchmark as ab
    import paged_kernel_engine as pke
    from scheduler import ContinuousBatchingEngine
    _wrap(pke)
    prompts = ab.load_prompts(workload, 200)[:B]
    # max_new_tokens high enough that no row finishes by the cap while profiling (under 100
    # decode steps run), and low enough that admission, which reserves prompt + max_new_tokens
    # per row, fits all B rows in B * 200 blocks: ceil((273 + 1999) / 16) = 142 for the longest
    big = 2000

    # decode: B rows in flight and no retire, so every timed step sees the same R
    eng = pke.PagedKernelEngine(max_batch_size=B, num_blocks=B * 200)
    for p in prompts:
        eng.submit(p, max_new_tokens=big)
    eng._admit()
    assert len(eng.running) == B, f"admitted {len(eng.running)} of {B} rows"
    for _ in range(5):
        eng._decode_step()
    step = lambda _: eng._decode_step()
    clean = _timed(step, 30)
    decode_trace = _profiled(step, None)
    decode = {"rows": len(eng.running), "unprofiled_step": clean}

    # same batch, same engine, decode step replayed from CUDA graphs
    g_eng = pke.PagedKernelEngine(max_batch_size=B, num_blocks=B * 200, cuda_graphs=True)
    for p in prompts:
        g_eng.submit(p, max_new_tokens=big)
    g_eng._admit()
    assert len(g_eng.running) == B, f"admitted {len(g_eng.running)} of {B} rows"
    for _ in range(5):
        g_eng._decode_step()
    graph_step = _timed(lambda _: g_eng._decode_step(), 30)
    del g_eng

    # same batch through scheduler.py (HF SDPA, contiguous cache): context for the step time
    ref = ContinuousBatchingEngine(max_batch_size=B)
    for p in prompts:
        ref.submit(p, max_new_tokens=big)
    ref._admit()
    for _ in range(5):
        ref._decode_step()
    scheduler_step = _timed(lambda _: ref._decode_step(), 30)
    del ref

    # prefill: one request admitted into an empty engine (engine built outside the timing)
    ptoks = ab.prompt_token_counts(prompts)
    order = sorted(range(B), key=lambda i: ptoks[i])
    prefill, traces = {}, {"decode_step": decode_trace}
    for label, i in (("median_prompt", order[B // 2]), ("longest_prompt", order[-1])):
        def fresh():
            e = pke.PagedKernelEngine(max_batch_size=1, num_blocks=200)
            e.submit(prompts[i], max_new_tokens=big)
            return e
        admit = lambda e: e._admit()
        admit(fresh())
        clean_p = _timed(admit, 10, setup=fresh)
        traces[f"prefill_{label}"] = _profiled(admit, fresh())
        prefill[label] = {"prompt_tokens": ptoks[i], "unprofiled_admit": clean_p}
    return {"config": {"B": B, "workload": workload, "dtype": "bfloat16"},
            "method": "host ms = exclusive Python-frame time per category from the profiler call tree; "
                      "scaled column = each category's share applied to the unprofiled median",
            "decode_step": decode, "graph_decode_step_same_batch": graph_step,
            "scheduler_decode_step_same_batch": scheduler_step,
            "prefill": prefill, "traces_gz_b64": traces}
