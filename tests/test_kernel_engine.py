"""Generation through the Triton kernel (paged_kernel_engine.py) checked against HF.

T2a: the original single decode step check (argmax must match the model's own decode).
Logits: teacher-forced decode over several prompts and steps, kernel engine (batched) vs
        HF SDPA bf16 vs HF fp32, so the kernel's error is judged against bf16's own error.
T2b: greedy output of the kernel engine vs scheduler.py on 24 mixed-length prompts. Any
     divergence must be a tie at bf16 resolution under the HF reference (bf16_tie_bound).
"""
import json, math, os

import pytest
import torch

pytestmark = pytest.mark.gpu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _engine(**kw):
    """The kernel engine, starting from the configuration these tests were written against;
    each test names what it turns on."""
    from paged_kernel_engine import PagedKernelEngine, SERIAL_EAGER
    return PagedKernelEngine(**{**SERIAL_EAGER, **kw})


def _dolly(n):
    with open(os.path.join(ROOT, "bench", "prompts", "dolly15k.jsonl")) as f:
        return [json.loads(line)["prompt"] for _, line in zip(range(n), f)]


def _ids(prompt):
    from engine import tok
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=False)
    return tok(text, return_tensors="pt")["input_ids"].cuda()


def test_t2a_single_decode_step():
    import paged_kernel_engine as pke
    pke.test_decode_step()


LOGIT_PROMPTS, LOGIT_STEPS = 6, 32


def _attn(name):
    """The decode attention kernel by name: K3 (one program per query head) or K5 (per KV head)."""
    import paged_kernel_engine as pke
    return {"k3": None, "k5": pke.paged_decode_gqa}[name]


@pytest.fixture(scope="module", params=["k3", "k5"])
def logit_errors(request):
    """Per (prompt, step) logit comparisons along one fp32-greedy token stream."""
    import paged_kernel_engine as pke
    attn = _attn(request.param)
    from engine import MODEL, model
    from transformers import AutoModelForCausalLM
    m32 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda().eval()
    prompts = _dolly(LOGIT_PROMPTS)
    kv = pke._new_pool(num_blocks=1024)
    tables, caches16, caches32, toks = [], [], [], []
    with torch.no_grad():
        for p in prompts:
            ids = _ids(p)
            out16 = model(input_ids=ids, use_cache=True)
            # Scatter before reusing the cache: the HF call below appends to it in place.
            tables.append(pke.scatter_prompt(kv, out16.past_key_values))
            caches16.append(out16.past_key_values)
            out32 = m32(input_ids=ids, use_cache=True)
            caches32.append(out32.past_key_values)
            toks.append(out32.logits[:, -1].argmax(-1, keepdim=True))
        rows = []
        for step in range(LOGIT_STEPS):
            for t in tables:
                assert t.append_token()
            k = pke.decode_logits(kv, torch.cat(toks), tables, attn).float()
            nxt = []
            for i in range(len(prompts)):
                h16 = model(input_ids=toks[i], past_key_values=caches16[i], use_cache=True).logits[0, -1].float()
                h32 = m32(input_ids=toks[i], past_key_values=caches32[i], use_cache=True).logits[0, -1].float()
                rows.append({"prompt": i, "step": step,
                             "kernel_vs_hf16": (k[i] - h16).abs().max().item(),
                             "kernel_vs_hf16_mean": (k[i] - h16).abs().mean().item(),
                             "kernel_vs_fp32": (k[i] - h32).abs().max().item(),
                             "kernel_vs_fp32_mean": (k[i] - h32).abs().mean().item(),
                             "hf16_vs_fp32": (h16 - h32).abs().max().item(),
                             "hf16_vs_fp32_mean": (h16 - h32).abs().mean().item(),
                             "top1_kernel_eq_hf16": bool(k[i].argmax() == h16.argmax()),
                             "top1_kernel_eq_fp32": bool(k[i].argmax() == h32.argmax()),
                             "top1_hf16_eq_fp32": bool(h16.argmax() == h32.argmax())})
                nxt.append(h32.argmax().view(1, 1))
            toks = nxt
    del m32
    torch.cuda.empty_cache()
    return rows


def _agg(rows, key):
    xs = [r[key] for r in rows]
    return {"max": max(xs), "mean": sum(xs) / len(xs)}


def test_decode_logits_vs_hf(logit_errors, measure):
    rows = logit_errors
    rate = lambda key: sum(r[key] for r in rows) / len(rows)
    summary = {
        "n_prompts": LOGIT_PROMPTS, "n_steps": LOGIT_STEPS, "n_comparisons": len(rows),
        "max_abs_logit_err": {k: _agg(rows, k)["max"] for k in ("kernel_vs_hf16", "kernel_vs_fp32", "hf16_vs_fp32")},
        "mean_abs_logit_err": {k: _agg(rows, k + "_mean")["mean"] for k in ("kernel_vs_hf16", "kernel_vs_fp32", "hf16_vs_fp32")},
        "top1_agreement": {k: rate(k) for k in ("top1_kernel_eq_hf16", "top1_kernel_eq_fp32", "top1_hf16_eq_fp32")},
    }
    measure.update(summary)
    err, mean, top1 = summary["max_abs_logit_err"], summary["mean_abs_logit_err"], summary["top1_agreement"]
    assert err["kernel_vs_fp32"] <= LOGIT_VS_BF16_FACTOR * err["hf16_vs_fp32"]
    assert mean["kernel_vs_fp32"] <= LOGIT_VS_BF16_FACTOR * mean["hf16_vs_fp32"]
    assert top1["top1_kernel_eq_fp32"] >= top1["top1_hf16_eq_fp32"] - TOP1_SLACK


# Set from bench/results/bench_tests_20261218T010132Z.json (measurement pass, L4), where the
# kernel engine's error vs fp32 matched HF bf16's own: max 1.088 vs 1.088, mean 0.0533 vs
# 0.0515, top-1 99.48% vs 99.48%. The claim under test is "the kernel engine is as accurate
# as HF's bf16 path", so the bound is HF bf16's own error vs fp32, with 25% headroom on the
# error and one disagreement in 50 steps on top-1.
LOGIT_VS_BF16_FACTOR = 1.25
TOP1_SLACK = 0.02

T2B_PROMPTS, T2B_BATCH, T2B_CAP = 24, 8, 64


def bf16_tie_bound(a, b):
    """Two bf16 ulps at the larger logit's magnitude. Every measured divergence had a gap of
    0 or 0.125, one ulp for logits in [16, 32): a tie at bf16 resolution."""
    return 2 * 2.0 ** (math.floor(math.log2(max(abs(a), abs(b), 1e-30))) - 7)


def _greedy(eng, prompts):
    reqs = [eng.submit(p, max_new_tokens=T2B_CAP) for p in prompts]
    done = {r.id: r.output_ids for r in eng.run()}
    return [done[r.id] for r in reqs]


def _divergence_report(prompts, a_out, b_out):
    """First divergence per prompt, with both tokens' logits under batch-1 HF bf16 on the
    shared prefix, so a divergence can be judged a bf16 tie or a real difference."""
    from engine import model
    report = []
    with torch.no_grad():
        for i, (a, b) in enumerate(zip(a_out, b_out)):
            j = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
            row = {"prompt": i, "a_len": len(a), "b_len": len(b), "first_divergence": j}
            if j is None and len(a) != len(b):
                row["first_divergence"] = j = min(len(a), len(b))
                row["note"] = "one side stopped early with an identical prefix"
            if j is not None and j < min(len(a), len(b)):
                ids = torch.cat([_ids(prompts[i]), torch.tensor([a[:j]], device="cuda", dtype=torch.long)], 1)
                logits = model(input_ids=ids).logits[0, -1].float()
                la, lb = logits[a[j]].item(), logits[b[j]].item()
                row.update(a_token=a[j], b_token=b[j], a_logit=la, b_logit=lb,
                           ref_logit_gap=abs(la - lb), tie_bound=bf16_tie_bound(la, lb),
                           ref_top1=int(logits.argmax()))
            report.append(row)
    return report


def _summarize_divergence(measure, report, **config):
    diverged = [r for r in report if r["first_divergence"] is not None]
    measure.update(**config, identical=len(report) - len(diverged), per_prompt=report,
                   tokens_compared=sum(min(r["a_len"], r["b_len"]) for r in report),
                   tokens_before_first_divergence=sum(
                       r["first_divergence"] if r["first_divergence"] is not None
                       else min(r["a_len"], r["b_len"]) for r in report))
    bad = [r for r in diverged if r.get("ref_logit_gap", 0.0) > r.get("tie_bound", 0.0)]
    assert not bad, f"divergences that are not bf16 ties: {bad}"


def test_t2b_kernel_engine_vs_scheduler(measure):
    """a = scheduler.py, b = kernel engine."""
    from scheduler import ContinuousBatchingEngine
    prompts = _dolly(T2B_PROMPTS)
    kern_eng = _engine(max_batch_size=T2B_BATCH, num_blocks=2048)
    kern = _greedy(kern_eng, prompts)
    assert kern_eng.kv.allocator.num_free() == 2048, "KV blocks leaked"
    sched = _greedy(ContinuousBatchingEngine(max_batch_size=T2B_BATCH), prompts)
    _summarize_divergence(measure, _divergence_report(prompts, sched, kern),
                          n_prompts=T2B_PROMPTS, batch=T2B_BATCH, cap=T2B_CAP)


def test_cuda_graph_engine_vs_eager(measure):
    """a = kernel engine eager, b = kernel engine replaying CUDA graphs."""
    prompts = _dolly(T2B_PROMPTS)
    eager = _greedy(_engine(max_batch_size=T2B_BATCH, num_blocks=2048), prompts)
    g_eng = _engine(max_batch_size=T2B_BATCH, num_blocks=2048, cuda_graphs=True)
    free0 = g_eng.kv.allocator.num_free()
    graphed = _greedy(g_eng, prompts)
    assert g_eng.kv.allocator.num_free() == free0, "KV blocks leaked"
    _summarize_divergence(measure, _divergence_report(prompts, eager, graphed),
                          n_prompts=T2B_PROMPTS, batch=T2B_BATCH, cap=T2B_CAP)


def test_mixed_engine_vs_unmixed(measure):
    """The default engine with and without mixed steps (mixed_budget=256), both on CUDA graphs:
    prompt chunks go through the padded mixed graphs and K6, so a padding, row-indexing or chunk-
    continuation bug in the graphed path shows up here. Batch shapes differ between the two, so tokens may diverge
    only at bf16 ties; every KV block must come back."""
    from paged_kernel_engine import PagedKernelEngine
    prompts = _dolly(T2B_PROMPTS)
    plain = _greedy(PagedKernelEngine(max_batch_size=T2B_BATCH, num_blocks=2048, min_admit=1, mixed_budget=None),
                    prompts)
    eng = PagedKernelEngine(max_batch_size=T2B_BATCH, num_blocks=2048, min_admit=1, mixed_budget=256)
    free0 = eng.kv.allocator.num_free()
    mixed = _greedy(eng, prompts)
    assert eng.kv.allocator.num_free() == free0, "KV blocks leaked"
    assert eng.mixed_log and eng.mixed_log[0][0] == 0, eng.mixed_log[:3]   # chunks on an empty batch first
    assert max(n for _, _, n, _ in eng.mixed_log) >= 2 and any(rows for rows, _, _, _ in eng.mixed_log)
    assert any(n > final for _, _, n, final in eng.mixed_log), eng.mixed_log   # prompts were split
    _summarize_divergence(measure, _divergence_report(prompts, plain, mixed),
                          n_prompts=T2B_PROMPTS, batch=T2B_BATCH, cap=T2B_CAP, mixed_steps=len(eng.mixed_log))


@pytest.mark.parametrize("kernel", ["k3", "k5"])
@pytest.mark.parametrize("rows", [8, 6])   # 8 fills the 8-row bucket exactly; 6 is padded to it
def test_cuda_graph_logits_vs_eager(rows, kernel, measure):
    """Teacher-forced decode on two identically filled pools, one eager, one through the
    graphs. Same kernels at the same shapes must give identical logits; a padded batch runs
    its GEMMs at a different row count, so it is held to bf16 noise instead."""
    import paged_kernel_engine as pke
    prompts = _dolly(rows)
    pools = [pke._new_pool(num_blocks=512) for _ in range(2)]
    attn = _attn(kernel)
    graphs = pke.DecodeGraphs(pools[1], max_batch=8, max_seq_len=2048, attn=attn)
    pools[0].allocator.allocate()          # mirror the scratch block so block ids line up
    tables, toks = [[], []], []
    with torch.no_grad():
        for p in prompts:
            out = pke.model(input_ids=_ids(p), use_cache=True)
            for side in (0, 1):
                tables[side].append(pke.scatter_prompt(pools[side], out.past_key_values))
            toks.append(out.logits[:, -1].argmax(-1, keepdim=True))
        last = torch.cat(toks)
        max_abs, top1_same, exact = 0.0, 0, 0
        for _ in range(16):
            for side in (0, 1):
                for t in tables[side]:
                    assert t.append_token()
            e = pke.decode_logits(pools[0], last, tables[0], attn).float()
            g = graphs(last[:, 0].tolist(), tables[1]).float()
            max_abs = max(max_abs, (e - g).abs().max().item())
            top1_same += int((e.argmax(-1) == g.argmax(-1)).all())
            exact += int(torch.equal(e, g))
            last = e.argmax(-1, keepdim=True)
    measure.update(rows=rows, bucket=next(b for b in graphs.buckets if b >= rows), steps=16,
                   max_abs_logit_diff=max_abs, steps_with_identical_top1=top1_same,
                   steps_bit_identical=exact)
    if rows in graphs.buckets:
        assert exact == 16
    else:
        assert top1_same == 16
        assert max_abs <= GRAPH_PADDED_MAX_ABS


def test_cuda_graph_padding_rows_after_shrink():
    """The graph's host buffers persist across calls. After a step with 8 rows, a step with 6 in
    the same bucket must point the two padding rows at the scratch block: if they kept the
    retired rows' block tables, they would write K/V into blocks the pool may have handed to a
    new sequence."""
    import paged_kernel_engine as pke
    pool = pke._new_pool(num_blocks=512)
    graphs = pke.DecodeGraphs(pool, max_batch=8, max_seq_len=2048, attn=pke.paged_decode_gqa)
    tables, last = [], []
    with torch.no_grad():
        for p in _dolly(8):
            out = pke.model(input_ids=_ids(p), use_cache=True)
            tables.append(pke.scatter_prompt(pool, out.past_key_values))
            last.append(out.logits[0, -1].argmax().item())
        for t in tables:
            assert t.append_token()
        graphs(last, tables).sum().item()
        retired = torch.tensor([b for t in tables[6:] for b in t.block_ids], device="cuda")
        before = [(k[retired].clone(), v[retired].clone()) for k, v in zip(pool.k_pool, pool.v_pool)]
        for t in tables[:6]:
            assert t.append_token()
        graphs(last[:6], tables[:6]).sum().item()
    for (k0, v0), k, v in zip(before, pool.k_pool, pool.v_pool):
        assert torch.equal(k[retired], k0) and torch.equal(v[retired], v0)


def test_long_prompt_alone_through_mixed_graphs(measure):
    """One ~900-token prompt on an idle graphed engine: its first three steps carry only non-final
    chunks, so nothing is sampled and no .tolist() syncs the stream. Each step's graph inputs must
    still be copied before the next step refills their pinned host buffers, or a chunk runs with the
    next chunk's tokens. Against the separate-prefill path, divergence only at bf16 ties."""
    from paged_kernel_engine import PagedKernelEngine
    from engine import tok
    prompt = tok.decode(tok(" ".join(_dolly(40)))["input_ids"][:880])   # ~900 tokens with the chat template
    out = {}
    for name, kw in (("plain", {"mixed_budget": None}), ("mixed", {})):
        eng = PagedKernelEngine(max_batch_size=4, num_blocks=512, **kw)
        r = eng.submit(prompt, max_new_tokens=32)
        eng.run()
        out[name] = r.output_ids
        if name == "mixed":
            assert [c for _, _, c, f in eng.mixed_log[:3]] == [1, 1, 1] and not any(f for *_, f in eng.mixed_log[:3])
    _summarize_divergence(measure, _divergence_report([prompt], [out["plain"]], [out["mixed"]]))


@pytest.mark.parametrize("rows", [0, 5])
def test_mixed_graph_vs_eager(rows):
    """Two mixed steps, each replayed from its graph and run eager on the same padded inputs, on two
    identically filled pools. Step 1 carries the first chunk of two prompts, step 2 the rest (chunks
    starting mid-block, attending to step 1's K/V through K6). Same kernels at the same shapes, so
    logits and every K/V a step writes must be bit-identical. rows=0: chunks with no decode rows (a
    one-row bucket of padding)."""
    from types import SimpleNamespace
    import paged_kernel_engine as pke
    pools = [pke._new_pool(num_blocks=512) for _ in range(2)]
    graphs = pke.DecodeGraphs(pools[1], max_batch=8, max_seq_len=2048, attn=pke.paged_decode_gqa,
                              chunk_buckets=(64, 128))
    pools[0].allocator.allocate()          # mirror the scratch block so block ids line up
    prompts = _dolly(rows + 8)
    riders = [_ids(p)[0].tolist() for p in prompts[rows:]]
    riders = [r for r in riders if 60 <= len(r) <= 120][:2]
    assert len(riders) == 2, [len(r) for r in riders]
    tables, req, last = [[], []], [[], []], []
    with torch.no_grad():
        for p in prompts[:rows]:
            out = pke.model(input_ids=_ids(p), use_cache=True)
            for side in (0, 1):
                tables[side].append(pke.scatter_prompt(pools[side], out.past_key_values))
            last.append(out.logits[0, -1].argmax().item())
        for side in (0, 1):
            for r in riders:
                req[side].append(SimpleNamespace(prompt_ids=r, table=pools[side].new_table()))
                assert req[side][-1].table.reserve(len(r))
        cut = (40, 30)                       # step 1: tokens [0, 40) and [0, 30); step 2: the rest
        for step in (0, 1):
            for side in (0, 1):
                for t in tables[side]:
                    assert t.append_token()
            chunks = [[(r, 0, c) if step == 0 else (r, c, len(r.prompt_ids) - c) for r, c in zip(req[side], cut)]
                      for side in (0, 1)]
            key = graphs.fill(last, tables[0], chunks[0])
            Rb = key[0]
            dev = [h.cuda() for h in (*graphs.host[Rb], *graphs.host[key])]
            e = pke._mixed_forward(pools[0], *dev, pke.paged_decode_gqa)
            e = torch.cat((e[:rows], e[Rb:Rb + 2]))
            g = graphs(last, tables[1], chunks[1])
            assert torch.equal(e, g), step
            written = torch.tensor([b for t in tables[0] + [r.table for r in req[0]] for b in t.block_ids], device="cuda")
            for (k0, k1), (v0, v1) in zip(zip(pools[0].k_pool, pools[1].k_pool), zip(pools[0].v_pool, pools[1].v_pool)):
                assert torch.equal(k0[written], k1[written]) and torch.equal(v0[written], v1[written]), step


# bench/results/bench_tests_20261218T054115Z.json measured 0.0 (bit-identical) for 6 rows padded
# to 8 on K3. That isn't guaranteed: cuBLAS may pick a different GEMM kernel at another row count or
# GPU, and on K5 bench_tests_20261225T061425Z.json measured 0.125: an RMSNorm gives the real rows a
# different result for 6 rows than for 8, whatever the padding rows hold, presumably its mean
# reduction's order (bench_padding_drift_20261225T181818Z.json, bench/padding_drift_diag.py). A padded batch may differ from eager by no more than the kernel engine's own measured
# max logit error against HF bf16 (0.875), i.e. padding must cost no more than bf16 already does.
GRAPH_PADDED_MAX_ABS = 0.875


def test_small_pool_defers_admission_and_never_leaks(measure):
    """A pool too small for every request at once: admission reserves each request's whole
    growth, so requests wait for blocks, no row is ever cut short, and every block comes back."""
    prompts = _dolly(12)
    # Requests need 7-8 blocks each to reach +64 tokens, the longest (273-token prompt) 21:
    # 24 blocks fit that one alone and about three of the others at once.
    num_blocks = 24
    eng = _engine(max_batch_size=8, num_blocks=num_blocks)
    reqs = [eng.submit(p, max_new_tokens=64) for p in prompts]
    peak_running = 0
    while eng.waiting or eng.running:
        eng.step()
        peak_running = max(peak_running, len(eng.running))
    from paged_kernel_engine import EOS_IDS
    truncated = [r.id for r in reqs if len(r.output_ids) < 64 and r.output_ids[-1] not in EOS_IDS]
    measure.update(peak_running=peak_running, truncated=truncated, tokens=[len(r.output_ids) for r in reqs])
    assert peak_running < 8, "pool never limited admission; the test exercised nothing"
    assert not truncated, "a row was cut short; admission must have reserved its blocks"
    assert {r.id for r in eng.completed} == {r.id for r in reqs}
    assert all(len(r.output_ids) >= 1 for r in reqs)
    assert eng.kv.allocator.num_free() == num_blocks


def _request_kv(eng, r, layer):
    """[length, H, D] K and V of one request, read back through its block table."""
    ids = torch.tensor(r.table.block_ids, device="cuda")
    n = r.table.length
    k = eng.kv.k_pool[layer][ids].permute(0, 2, 1, 3).reshape(-1, N_KV_HEADS, 128)[:n]
    v = eng.kv.v_pool[layer][ids].permute(0, 2, 1, 3).reshape(-1, N_KV_HEADS, 128)[:n]
    return k.float(), v.float()


N_KV_HEADS = 2


def test_batched_prefill_matches_serial(measure):
    """The same 8 prompts admitted one forward each vs one left-padded forward together."""
    prompts = _dolly(8)
    engs = [_engine(max_batch_size=8, num_blocks=512),
            _engine(max_batch_size=8, num_blocks=512, prefill_batch_tokens=8192)]
    reqs = [[e.submit(p, max_new_tokens=8) for p in prompts] for e in engs]
    for e in engs:
        e._admit()
    serial, batched = reqs
    pairs = [(a, b) for rs, rb in zip(serial, batched) for layer in (0, 13, 27)
             for a, b in zip(_request_kv(engs[0], rs, layer), _request_kv(engs[1], rb, layer))]
    kv_err = max((a - b).abs().max().item() for a, b in pairs)
    kv_rel = max(((a - b).norm() / a.norm()).item() for a, b in pairs)
    firsts = [(rs.output_ids[0], rb.output_ids[0]) for rs, rb in zip(serial, batched)]
    report = _divergence_report(prompts, [[a] for a, _ in firsts], [[b] for _, b in firsts])
    measure.update(kv_max_abs_diff_layers_0_13_27=kv_err, kv_max_rel_norm_err=kv_rel,
                   first_tokens_identical=sum(a == b for a, b in firsts), n=len(firsts))
    _summarize_divergence(measure, report, n_prompts=8)
    assert kv_rel <= BATCHED_PREFILL_KV_MAX_REL


# bench/results/bench_tests_20261218T070816Z.json measured 4.2% (relative norm error, worst of
# 8 prompts x layers 0/13/27 x K/V). That is bf16 accumulation, not a padding bug: in fp32 the same
# comparison agrees to 1e-5 (tests/test_cpu_equivalence.py), and in bf16 the gap is 0 at layer 0
# and grows with depth. 8% is twice the measured value; correctness is guarded by the fp32 test.
BATCHED_PREFILL_KV_MAX_REL = 0.08


def test_batched_prefill_engine_vs_serial(measure):
    """a = graphs + serial prefill, b = graphs + batched prefill with min_admit=4."""
    prompts = _dolly(T2B_PROMPTS)
    serial = _greedy(_engine(max_batch_size=T2B_BATCH, num_blocks=2048, cuda_graphs=True), prompts)
    b_eng = _engine(max_batch_size=T2B_BATCH, num_blocks=2048, cuda_graphs=True,
                              prefill_batch_tokens=8192, min_admit=4)
    free0 = b_eng.kv.allocator.num_free()
    batched = _greedy(b_eng, prompts)
    assert b_eng.kv.allocator.num_free() == free0, "KV blocks leaked"
    _summarize_divergence(measure, _divergence_report(prompts, serial, batched),
                          n_prompts=T2B_PROMPTS, batch=T2B_BATCH, cap=T2B_CAP)


def test_packed_prefill_engine_vs_padded(measure):
    """a = graphs + left-padded batched prefill (paged_kernel_graphs_bp_min4), b = the same with
    packed prefill (paged_kernel_graphs_packed). Exactness is proven in fp32 on CPU
    (tests/test_cpu_equivalence.py); in bf16 every divergence must be a tie."""
    prompts = _dolly(T2B_PROMPTS)
    common = dict(max_batch_size=T2B_BATCH, num_blocks=2048, cuda_graphs=True, min_admit=4)
    padded = _greedy(_engine(**common, prefill_batch_tokens=8192), prompts)
    p_eng = _engine(**common, prefill_batch_tokens=2048, packed_prefill=True)
    free0 = p_eng.kv.allocator.num_free()
    packed = _greedy(p_eng, prompts)
    assert p_eng.kv.allocator.num_free() == free0, "KV blocks leaked"
    run, real = (sum(x) for x in list(zip(*p_eng.prefill_log))[:2])
    assert run == real
    measure.update(packed_forwards=len(p_eng.prefill_log), prefill_tokens=real)
    _summarize_divergence(measure, _divergence_report(prompts, padded, packed),
                          n_prompts=T2B_PROMPTS, batch=T2B_BATCH, cap=T2B_CAP)


def _prompts_with_tail_and_without(n_scan=300):
    """One dolly prompt whose token count is a multiple of 16 (nothing to copy at fork) and
    one that isn't (a partial last block every sample gets its own copy of)."""
    from engine import tok
    with_tail = without = None
    for p in _dolly(n_scan):
        L = len(tok(tok.apply_chat_template([{"role": "user", "content": p}],
                                            add_generation_prompt=True, tokenize=False))["input_ids"])
        if L % 16 == 0 and without is None:
            without = p
        elif L % 16 and with_tail is None:
            with_tail = p
    assert with_tail and without
    return [without, with_tail]


def test_prompt_sharing_layout_and_block_count(measure):
    from kv_cache import BLOCK_SIZE
    prompts, G = _prompts_with_tail_and_without(), 4
    shared = _engine(max_batch_size=8, num_blocks=512)
    separate = _engine(max_batch_size=8, num_blocks=512)
    groups = [shared.submit_group(p, G, max_new_tokens=8) for p in prompts]
    for p in prompts:
        for _ in range(G):
            separate.submit(p, max_new_tokens=8)
    shared._admit()
    separate._admit()
    expected = 0
    for g in groups:
        p = g[0].table.length
        n_full, tail = divmod(p, BLOCK_SIZE)
        expected += -(-p // BLOCK_SIZE) + (G - 1) * (tail > 0)
        for s in g[1:]:
            assert s.table.block_ids[:n_full] == g[0].table.block_ids[:n_full]
            assert (s.table.block_ids[-1] != g[0].table.block_ids[-1]) == (tail > 0)
    used = lambda e: e.kv.allocator.num_blocks - e.kv.allocator.num_free()
    measure.update(blocks_shared=used(shared), blocks_separate=used(separate),
                   prompt_lengths=[g[0].table.length for g in groups])
    assert used(shared) == expected
    assert used(shared) < used(separate)


def test_prompt_sharing_matches_separate_requests(measure):
    """a = 4 separate submissions per prompt, b = submit_group(prompt, 4)."""
    prompts, G = _prompts_with_tail_and_without() + _dolly(2), 4
    sep_eng = _engine(max_batch_size=16, num_blocks=1024, cuda_graphs=True,
                                prefill_batch_tokens=8192, min_admit=4)
    sep_reqs = [[sep_eng.submit(p, max_new_tokens=T2B_CAP) for _ in range(G)] for p in prompts]
    sep_eng.run()
    sh_eng = _engine(max_batch_size=16, num_blocks=1024, cuda_graphs=True,
                               prefill_batch_tokens=8192, min_admit=4)
    free0 = sh_eng.kv.allocator.num_free()
    sh_reqs = [sh_eng.submit_group(p, G, max_new_tokens=T2B_CAP) for p in prompts]
    sh_eng.run()
    assert sh_eng.kv.allocator.num_free() == free0, "KV blocks leaked"
    # greedy: every sample of a group runs the same tokens in the same batch
    for g in sh_reqs:
        assert all(s.output_ids == g[0].output_ids for s in g[1:])
    flat = lambda groups: [r.output_ids for g in groups for r in g]
    expanded = [p for p in prompts for _ in range(G)]
    _summarize_divergence(measure, _divergence_report(expanded, flat(sep_reqs), flat(sh_reqs)),
                          n_prompts=len(prompts), samples_per_prompt=G, cap=T2B_CAP)


def test_gqa_attention_engine_vs_k3(measure):
    """a = the default engine (graphs, prompts riding on decode steps) on K3, b = the same on K5. In bf16 every
    divergence must be a tie; K5 rounds attention probabilities to bf16 as SDPA does."""
    from paged_kernel_engine import PagedKernelEngine
    prompts = _dolly(T2B_PROMPTS)
    k3 = _greedy(PagedKernelEngine(max_batch_size=T2B_BATCH, num_blocks=2048, gqa_attention=False), prompts)
    eng = PagedKernelEngine(max_batch_size=T2B_BATCH, num_blocks=2048, gqa_attention=True)
    free0 = eng.kv.allocator.num_free()
    k5 = _greedy(eng, prompts)
    assert eng.kv.allocator.num_free() == free0, "KV blocks leaked"
    _summarize_divergence(measure, _divergence_report(prompts, k3, k5),
                          n_prompts=T2B_PROMPTS, batch=T2B_BATCH, cap=T2B_CAP)


@pytest.mark.parametrize("gqa_attention", [False, True], ids=["k3", "k5"])
def test_seeded_sampling_reproduces_under_cuda_graphs(gqa_attention, measure):
    """Same prompts, same seeds, same configuration (the default: graphs, mixed steps): identical tokens
    and logprobs. Then the same requests at a different batch size, to measure (not assert)
    how often bf16 batch-shape noise changes a sample."""
    from paged_kernel_engine import PagedKernelEngine
    prompts = _dolly(8)

    def run(B):
        eng = PagedKernelEngine(max_batch_size=B, num_blocks=2048, gqa_attention=gqa_attention)
        reqs = [r for i, p in enumerate(prompts)
                for r in eng.submit_group(p, 4, max_new_tokens=48, temperature=1.0, seed=i)]
        eng.run()
        return [(r.output_ids, r.logprobs) for r in reqs]

    a, b, small = run(32), run(32), run(4)
    assert a == b
    first_div = [next((i for i, (x, y) in enumerate(zip(p[0], q[0])) if x != y), None) for p, q in zip(a, small)]
    measure.update(sequences=len(a), identical_at_b4=sum(d is None for d in first_div), first_divergence_at_b4=first_div)
