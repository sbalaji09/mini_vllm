"""
Where does a PagedKernelEngine decode step (and a prefill) spend its time?

Run on GPU via:  modal run bench/modal_run.py --job profile

Engine code is not edited. Two functions the engine looks up as module globals at call
time (paged_decode_batched, _block_tables_tensor) are rebound here to the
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
           "_block_tables_tensor": "block-table construction"}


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
    ("write_prompts", "prompt K/V write (write_prompts)"),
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
    eng = pke.PagedKernelEngine(max_batch_size=B, num_blocks=B * 200, **pke.SERIAL_EAGER)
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
    g_eng = pke.PagedKernelEngine(max_batch_size=B, num_blocks=B * 200, **{**pke.SERIAL_EAGER, "cuda_graphs": True})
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
            e = pke.PagedKernelEngine(max_batch_size=1, num_blocks=200, **pke.SERIAL_EAGER)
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


# ---- graphed decode step: GPU time by kernel category ----

# (substring of the lowercased kernel name, category); first match wins. GEMMs are split
# afterwards: the last GEMM of each step is the lm_head.
KERNEL_CATEGORIES = [
    ("paged_decode_batched", "attention (Triton paged kernel)"),
    ("paged_decode_gqa", "attention (Triton paged kernel)"),
    ("argmax_logprob", "sampler (K4 argmax + logprob)"),
    ("index", "K/V slot writes (index_put)"),
    ("gemm", "GEMM"), ("gemv", "GEMM"), ("cutlass", "GEMM"), ("xmma", "GEMM"), ("cublas", "GEMM"),
    ("splitk", "GEMM"), ("s16816", "GEMM"), ("matmul", "GEMM"),
    ("elementwise", "elementwise / norm / activation / RoPE / residual"),
    ("reduce", "elementwise / norm / activation / RoPE / residual"),
    ("cat", "elementwise / norm / activation / RoPE / residual"),
    ("copy", "elementwise / norm / activation / RoPE / residual"),
]
LM_HEAD = "lm_head GEMM (151,936 outputs)"


def _category(name):
    low = name.lower()
    return next((cat for key, cat in KERNEL_CATEGORIES if key in low), "other")


def kernel_breakdown(events, steps):
    """GPU ms per step by category from a profiler trace covering `steps` decode steps, plus
    each category's most expensive kernel names (the evidence for the classification)."""
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    copies = [e for e in events if e.get("cat") == "gpu_memcpy" or e.get("cat") == "gpu_memset"]
    cats = [_category(k["name"]) for k in kernels]
    # the lm_head is the last GEMM before each step's sampler kernel (or the trace's end)
    last_gemm = None
    for i, c in enumerate(cats):
        if c == "GEMM":
            last_gemm = i
        elif c.startswith("sampler") and last_gemm is not None:
            cats[last_gemm], last_gemm = LM_HEAD, None
    if last_gemm is not None:
        cats[last_gemm] = LM_HEAD
    ms, names = defaultdict(float), defaultdict(Counter)
    for k, c in zip(kernels, cats):
        ms[c] += k["dur"] / 1e3
        names[c][k["name"][:90]] += k["dur"] / 1e3
    for e in copies:
        ms["memcpy / memset (host-to-device inputs)"] += e["dur"] / 1e3
    # GPU busy = union of kernel and copy intervals, so overlap is not double counted
    spans = sorted((e["ts"], e["ts"] + e["dur"]) for e in kernels + copies)
    busy, end = 0.0, None
    for s, t in spans:
        if end is None or s > end:
            busy, end = busy + (t - s), t
        elif t > end:
            busy, end = busy + (t - end), t
    total = sum(ms.values())
    return {"steps": steps, "kernels_per_step": round(len(kernels) / steps, 1),
            "gpu_ms_per_step": {c: round(v / steps, 3) for c, v in sorted(ms.items(), key=lambda kv: -kv[1])},
            "share": {c: round(v / total, 4) for c, v in sorted(ms.items(), key=lambda kv: -kv[1])},
            "gpu_kernel_ms_per_step": round(total / steps, 3), "gpu_busy_ms_per_step": round(busy / 1e3 / steps, 3),
            "top_kernels_ms_per_step": {c: {n: round(v / steps, 3) for n, v in cnt.most_common(4)}
                                        for c, cnt in names.items()}}


def _trace_events(fn, steps):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            fn()
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        path = f.name
    prof.export_chrome_trace(path)
    with open(path) as f:
        return json.load(f)["traceEvents"]


def graph_breakdown(batch_sizes=(128, 32), workload="dolly15k", warm_steps=40, steps=10, kernels=("k3", "k5")):
    """The decode step as the benchmarks run it (default engine, CUDA graphs), per batch size:
    wall time of the whole step and of the graph replay alone, then GPU time by kernel
    category for the replayed step. warm_steps of decode first, so contexts sit near a closed-
    loop run's (prompt plus a few dozen tokens). The same forward is also profiled eager, the
    fallback if the profiler can't see kernels inside a graph replay."""
    import ab_benchmark as ab
    import paged_kernel_engine as pke
    # No row may stop while profiling, or the batch shrinks mid-measurement; a step's work does
    # not depend on which token was drawn. _decode_step reads EOS_IDS at call time.
    eos, pke.EOS_IDS = pke.EOS_IDS, frozenset()
    out = {}
    prompts_all = ab.load_prompts(workload, max(batch_sizes))
    for kernel in kernels:
        for B in batch_sizes:
            eng = pke.PagedKernelEngine(max_batch_size=B, num_blocks=B * 60, cuda_graphs=True,
                                        gqa_attention=kernel == "k5")
            for p in prompts_all[:B]:
                eng.submit(p, max_new_tokens=512)   # no row reaches the cap while profiling
            eng._admit()
            assert len(eng.running) == B, f"admitted {len(eng.running)} of {B} rows"
            for _ in range(warm_steps):
                eng._decode_step()
            assert not any(r.finished for r in eng.running), "a row finished during warm-up"
            mean_ctx = statistics.mean(r.table.length for r in eng.running)
            step = _timed(lambda _: eng._decode_step(), 20)

            def replay(_):
                for r in eng.running:
                    r.table.append_token()
                last = torch.cat([r.last_token for r in eng.running], dim=0)
                return eng.graphs(last, [r.table for r in eng.running])
            replay_only = _timed(replay, 20)
            graphed = kernel_breakdown(_trace_events(lambda: eng._decode_step(), steps), steps)

            def eager():
                for r in eng.running:
                    r.table.append_token()
                last = torch.cat([r.last_token for r in eng.running], dim=0)
                logits = pke.decode_logits(eng.kv, last, [r.table for r in eng.running], eng.attn)
                pke.sample(logits, eng.running)
            eager_bd = kernel_breakdown(_trace_events(eager, steps), steps)
            out[f"{kernel}_B{B}"] = {"rows": B, "mean_context_tokens": round(mean_ctx, 1),
                            "step_wall": step, "graph_replay_wall": replay_only,
                            "graphed": graphed, "eager_same_shapes": eager_bd}
            del eng
            torch.cuda.empty_cache()
    pke.EOS_IDS = eos
    return {"config": {"batch_sizes": list(batch_sizes), "kernels": list(kernels), "workload": workload, "warm_steps": warm_steps,
                       "profiled_steps": steps, "engine": "PagedKernelEngine defaults (CUDA graphs, packed prefill)"},
            "graph_breakdown": out}


# ---- today's default engine end to end, and its decode step's GEMMs one by one ----

PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _labelled_kernels(events):
    """GPU ms per user_annotation label: each GEMM kernel goes to the innermost annotation whose CPU
    span contains the runtime call that launched it (matched by correlation id). Other kernels,
    including ones launched inside a label (a biased linear's bias copy), go to their name category
    (KERNEL_CATEGORIES), so a label holds its GEMMs only."""
    notes = sorted((e for e in events if e.get("cat") == "user_annotation"), key=lambda e: e["ts"])
    launches = {e["args"]["correlation"]: e for e in events
                if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    ms = defaultdict(float)
    for k in (e for e in events if e.get("cat") == "kernel"):
        launch = launches.get(k.get("args", {}).get("correlation"))
        label = None
        if launch is not None and _category(k["name"]) == "GEMM":
            inside = [n for n in notes if n["ts"] <= launch["ts"] <= n["ts"] + n["dur"]]
            if inside:
                label = min(inside, key=lambda n: n["dur"])["name"]
        ms[label or _category(k["name"])] += k["dur"] / 1e3
    return ms


def _weight_bytes():
    import paged_kernel_engine as pke
    layer = pke.layers[0]
    per = {n: sum(p.numel() * p.element_size() for p in getattr(layer.self_attn if n.endswith(("q_proj", "k_proj", "v_proj", "o_proj")) else layer.mlp, n).parameters())
           for n in PROJECTIONS}
    out = {n: b * len(pke.layers) for n, b in per.items()}
    out["lm_head"] = pke.lm_head.weight.numel() * pke.lm_head.weight.element_size()
    return out


def default_profile(batch_sizes=(32, 128), workload="dolly15k", n=1000, cap=128, warm_steps=40, steps=10):
    """The default engine (paged_kernel_graphs_packed_gqa_rule: K5, packed prefill, min_admit =
    max(4, B // 16), CUDA graphs), per batch size: one closed-loop run (its prefill / decode split
    from the harness's phases), then the graphed decode step's GPU time by kernel category, and
    the same step eager with every projection's forward labelled, so each GEMM is timed on its own
    and its achieved bandwidth is weight bytes / time."""
    import ab_benchmark as ab
    import paged_kernel_engine as pke
    variant = "paged_kernel_graphs_packed_gqa_rule"
    weight_bytes = _weight_bytes()
    out = {}
    for B in batch_sizes:
        run = ab.bench(workload, n, B, cap, (variant,), reps=1)["runs"][0]
        ph, s = run["phases"], run["summary"]
        # the decode step, as graph_breakdown measures it (rows never finish, contexts near a run's)
        eos, pke.EOS_IDS = pke.EOS_IDS, frozenset()
        eng = ab.make_engine(variant, B, B * 60)
        for p in ab.load_prompts(workload, B):
            eng.submit(p, max_new_tokens=512)
        eng._admit()
        assert len(eng.running) == B, f"admitted {len(eng.running)} of {B} rows"
        for _ in range(warm_steps):
            eng._decode_step()
        mean_ctx = statistics.mean(r.table.length for r in eng.running)
        step = _timed(lambda _: eng._decode_step(), 20)
        graphed = kernel_breakdown(_trace_events(lambda: eng._decode_step(), steps), steps)
        # eager, with each projection's forward inside a profiler label (hooks only for this pass)
        handles = []
        for layer in pke.layers:
            for name in PROJECTIONS:
                mod = getattr(layer.self_attn if name in PROJECTIONS[:4] else layer.mlp, name)
                def pre(m, inp, name=name):
                    m._rf = record_function(name)
                    m._rf.__enter__()
                def post(m, inp, o):
                    m._rf.__exit__(None, None, None)
                handles += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]

        def eager():
            for r in eng.running:
                r.table.append_token()
            last = torch.cat([r.last_token for r in eng.running], dim=0)
            pke.sample(pke.decode_logits(eng.kv, last, [r.table for r in eng.running], eng.attn), eng.running)
        with torch.no_grad():
            labelled = _labelled_kernels(_trace_events(eager, steps))
        for h in handles:
            h.remove()
        pke.EOS_IDS = eos
        lab = {k: v / steps for k, v in labelled.items()}
        eager_gemm = sum(lab.get(n, 0.0) for n in PROJECTIONS)
        graphed_gemm = graphed["gpu_ms_per_step"].get("GEMM", 0.0)
        gemms = {}
        for name in PROJECTIONS:
            eager_ms = lab.get(name, 0.0)
            # the eager split, scaled to the graphed step's GEMM total (same kernels, measured within 2%)
            ms = eager_ms * graphed_gemm / eager_gemm if eager_gemm else 0.0
            gemms[name] = {"eager_ms": round(eager_ms, 3), "graphed_ms_scaled": round(ms, 3),
                           "weight_mb": round(weight_bytes[name] / 1e6, 1),
                           "achieved_gb_s": round(weight_bytes[name] / (ms / 1e3) / 1e9, 1) if ms else None}
        lm = graphed["gpu_ms_per_step"].get(LM_HEAD, 0.0)
        gemms["lm_head"] = {"graphed_ms": round(lm, 3), "weight_mb": round(weight_bytes["lm_head"] / 1e6, 1),
                            "achieved_gb_s": round(weight_bytes["lm_head"] / (lm / 1e3) / 1e9, 1) if lm else None}
        out[f"B{B}"] = {
            "closed_loop": {"tok_s": s["throughput_tok_s"], "span_s": s["span_s"], "prefill_s": ph["admit_s"],
                            "decode_s": ph["decode_retire_s"], "steps": ph["steps"],
                            "prefill_forwards": len(ph.get("prefill_forwards", [])),
                            "p99_latency_s": s["latency_s"]["p99"], "p99_ttft_s": s["ttft_s"]["p99"]},
            "decode_step": {"rows": B, "mean_context_tokens": round(mean_ctx, 1), "step_wall": step,
                            "graphed": graphed, "eager_labelled_ms_per_step": {k: round(v, 3) for k, v in lab.items()},
                            "gemms": gemms}}
        del eng
        torch.cuda.empty_cache()
    return {"config": {"variant": variant, "batch_sizes": list(batch_sizes), "workload": workload, "n": n,
                       "cap": cap, "warm_steps": warm_steps, "profiled_steps": steps, "l4_peak_gb_s": 300},
            "default_profile": out}


# ---- the graphed decode step's host side, piece by piece ----

def decode_host_breakdown(batch_sizes=(32, 128), workload="dolly15k", warm_steps=40, steps=30):
    """Wall time of each piece of the default engine's graphed decode step, run in order exactly as
    _decode_step and DecodeGraphs.__call__ run them. Host pieces before the replay can't overlap GPU
    work (the previous step ended in a sync), and the replay is timed to its sync, so the pieces add
    up to the step. Rows never finish (EOS disabled), so every step sees the same batch."""
    import ab_benchmark as ab
    import paged_kernel_engine as pke
    variant = "paged_kernel_graphs_packed_gqa_rule"
    eos, pke.EOS_IDS = pke.EOS_IDS, frozenset()
    out = {}
    for B in batch_sizes:
        eng = ab.make_engine(variant, B, B * 60)
        for p in ab.load_prompts(workload, B):
            eng.submit(p, max_new_tokens=512)
        eng._admit()
        assert len(eng.running) == B
        for _ in range(warm_steps):
            eng._decode_step()
        g = eng.graphs
        pieces = defaultdict(list)
        with torch.no_grad():
            for _ in range(steps):
                torch.cuda.synchronize()
                t = [time.perf_counter()]
                for r in eng.running:
                    r.table.append_token()
                t.append(time.perf_counter())
                last = torch.cat([r.last_token for r in eng.running], dim=0)
                tables = [r.table for r in eng.running]
                t.append(time.perf_counter())
                R = len(tables)
                Rb = next(b for b in g.buckets if b >= R)
                graph, tokens, seq_lens, bt, gout = g.graphs[Rb]
                tokens[:R].copy_(last)
                tokens[R:].zero_()
                seq_lens.copy_(torch.tensor([x.length for x in tables] + [1] * (Rb - R), dtype=torch.int32))
                t.append(time.perf_counter())
                rows = [x.block_ids + [g.scratch] * (g.max_blocks - len(x.block_ids)) for x in tables]
                rows += [[g.scratch] * g.max_blocks] * (Rb - R)
                bt.copy_(torch.tensor(rows, dtype=torch.int32))
                t.append(time.perf_counter())
                graph.replay()
                torch.cuda.synchronize()
                t.append(time.perf_counter())
                nxt, lp = pke.sample(gout[:R], eng.running)
                ids, lps = nxt.tolist(), lp.tolist()
                t.append(time.perf_counter())
                for i, (r, tid, lpi) in enumerate(zip(eng.running, ids, lps)):
                    r.output_ids.append(tid)
                    r.logprobs.append(lpi)
                    r.last_token = nxt[i:i + 1, None]
                t.append(time.perf_counter())
                eng._retire()
                t.append(time.perf_counter())
                names = ("append_token loop", "cat last tokens + tables list", "tokens and seq_lens inputs",
                         "block-table rows (Python lists -> tensor -> copy)", "graph replay to sync",
                         "sample + .tolist() syncs", "per-row bookkeeping loop", "_retire")
                for n, a, b in zip(names, t, t[1:]):
                    pieces[n].append((b - a) * 1e3)
                pieces["whole step"].append((t[-1] - t[0]) * 1e3)
                # the lean path's input fill (DecodeGraphs.call_lean up to the replay), timed on its own
                ids = [r.last_id for r in eng.running]
                torch.cuda.synchronize()
                a = time.perf_counter()
                th, sh, bh = g.host[Rb]
                tn, sn, bn = th.numpy(), sh.numpy(), bh.numpy()
                tn[:R, 0] = ids
                tn[R:] = 0
                sn[:R] = [x.length for x in tables]
                sn[R:] = 1
                bn.fill(g.scratch)
                for i, x in enumerate(tables):
                    bn[i, :len(x.block_ids)] = x.block_ids
                tokens.copy_(th, non_blocking=True)
                seq_lens.copy_(sh, non_blocking=True)
                bt.copy_(bh, non_blocking=True)
                pieces["lean: graph inputs (pinned NumPy fill + copies)"].append((time.perf_counter() - a) * 1e3)
                torch.cuda.synchronize()
        step = _timed(lambda _: eng._decode_step(), 20)
        eng.lean_host = True
        lean_step = _timed(lambda _: eng._decode_step(), 20)
        eng.lean_host = False
        out[f"B{B}"] = {"rows": B, "mean_context_tokens": round(statistics.mean(r.table.length for r in eng.running), 1),
                        "median_ms": {n: round(statistics.median(v), 3) for n, v in pieces.items()},
                        "real_decode_step": step, "real_decode_step_lean": lean_step}
        del eng
        torch.cuda.empty_cache()
    pke.EOS_IDS = eos
    return {"config": {"variant": variant, "batch_sizes": list(batch_sizes), "warm_steps": warm_steps, "steps": steps},
            "decode_host_breakdown": out}
