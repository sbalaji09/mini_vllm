"""
Render the README's result tables from the committed JSONs in bench/results/.

    python bench/report.py            # markdown on stdout

Uses the newest file of each kind. Every table names the file it came from, so every number
in the README traces back to a committed raw result.
"""
import glob, json, os, statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "bench", "results")


def latest(prefix):
    # the digit keeps "bench_open" from also matching "bench_open_kernel_..."
    files = sorted(glob.glob(os.path.join(RES, f"{prefix}_[0-9]*.json")))
    return (files[-1], json.load(open(files[-1]))) if files else (None, None)


def rel(path):
    return os.path.relpath(path, ROOT)


def ms(xs):
    m = statistics.mean(xs)
    s = statistics.stdev(xs) if len(xs) > 1 else 0.0
    return m, s


def fmt(xs, nd=1):
    m, s = ms(xs)
    return f"{m:.{nd}f} ± {s:.{nd}f}" if len(xs) > 1 else f"{m:.{nd}f}"


def group(runs):
    out = {}
    for r in runs:
        out.setdefault((r["rate_req_s"], r["engine"]), []).append(r)
    return out


def _decoding(c):
    # older files have no per-engine temperature: every engine was greedy then
    sampled = {e: t for e, t in c.get("temperature", {}).items() if t}
    return "greedy" if not sampled else "greedy except " + ", ".join(f"`{e}` sampled at T={t:g}" for e, t in sampled.items())


def bench_table(path, doc):
    lines = []
    for b in doc["benches"]:
        c = b["config"]
        lines.append(f"Source: [`{rel(path)}`]({rel(path)}) · workload `{c['workload']}`, N={c['n']}"
                     + (f" prompts × {c['group_size']} samples" if c.get("group_size", 1) > 1 else "") + ", "
                     f"B={c['max_batch_size']}, max_new_tokens={c['max_new_tokens']}, {c['reps']} reps, "
                     f"{c['dtype']}, {_decoding(c)}, {doc['env']['gpu']}, git `{doc['git']['sha'][:7]}`\n")
        g = group(b["runs"])
        rates = sorted({k[0] for k in g}, key=lambda x: -1 if x is None else x)
        for rate in rates:
            if rate is not None:
                lines.append(f"\n**Offered load {rate} req/s** (Poisson)\n")
            lines.append("| engine | output tok/s | req/s | latency p50 (s) | p90 | p99 | max | TTFT p50 (s) | TTFT p99 | peak MB |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for e in c["engines"]:
                rs = g.get((rate, e))
                if not rs:
                    continue
                S = [r["summary"] for r in rs]
                lines.append(
                    f"| {e} | {fmt([s['throughput_tok_s'] for s in S])} | {fmt([s['throughput_req_s'] for s in S], 2)} | "
                    f"{fmt([s['latency_s']['p50'] for s in S], 2)} | {fmt([s['latency_s']['p90'] for s in S], 2)} | "
                    f"{fmt([s['latency_s']['p99'] for s in S], 2)} | {fmt([s['latency_s']['max'] for s in S], 2)} | "
                    f"{fmt([s['ttft_s']['p50'] for s in S], 2)} | {fmt([s['ttft_s']['p99'] for s in S], 2)} | "
                    f"{fmt([s['peak_mem_mb'] for s in S], 0)} |")
            ratios = ratio_lines(g, rate, c["engines"])
            if ratios:
                lines.append("\n" + ratios)
        lines.append("")
    return "\n".join(lines)


def ratio_lines(g, rate, engines):
    """Per-rep ratios vs static (same rep, same arrivals), then mean ± std over reps."""
    base = {r["rep"]: r["summary"] for r in g.get((rate, "static"), [])}
    if not base:
        return ""
    out = []
    for e in engines:
        if e == "static" or (rate, e) not in g:
            continue
        reps = [(r["summary"], base[r["rep"]]) for r in g[(rate, e)] if r["rep"] in base]
        tp = [s["throughput_tok_s"] / b["throughput_tok_s"] for s, b in reps]
        p99 = [b["latency_s"]["p99"] / s["latency_s"]["p99"] for s, b in reps]
        out.append(f"{e} ÷ static throughput: {fmt(tp, 2)}× · static ÷ {e} P99 latency: {fmt(p99, 2)}× "
                   f"(above 1 means {e} is better)")
    return "  \n".join(out)


def _cat_table(block, unprof_ms):
    prof, scaled = block["profiled"], block["host_ms_scaled_to_unprofiled"]
    tot = sum(v for k, v in prof["host_ms_exclusive"].items() if k != "profiler instrumentation")
    lines = ["| category | share of host time | ≈ ms of the unprofiled time | GPU kernel ms |",
             "|---|---|---|---|"]
    for k, v in prof["host_ms_exclusive"].items():
        if k == "profiler instrumentation":
            continue
        lines.append(f"| {k} | {100 * v / tot:.0f}% | {scaled[k]:.1f} | {prof['gpu_kernel_ms'].get(k, 0.0):.2f} |")
    return lines


def profile_section(path, doc):
    p = doc["profile"]
    d = p["decode_step"]
    base = rel(path).replace(".json", "")
    lines = [f"Source: [`{rel(path)}`]({rel(path)}); traces `{base}.<decode_step|prefill_*>.trace.json.gz`. "
             f"{p['method']}.\n",
             f"**Decode step**, {d['rows']} rows: **{d['unprofiled_step']['median_ms']:.1f} ms** median "
             f"(range {d['unprofiled_step']['min_ms']:.1f} to {d['unprofiled_step']['max_ms']:.1f}, "
             f"{d['unprofiled_step']['iters']} steps). scheduler.py on the same batch: "
             f"{p['scheduler_decode_step_same_batch']['median_ms']:.1f} ms. "
             + (f"Same engine replaying CUDA graphs: {p['graph_decode_step_same_batch']['median_ms']:.1f} ms. "
                if "graph_decode_step_same_batch" in p else "") +
             f"GPU kernels busy {d['profiled']['gpu_busy_ms']:.1f} ms per step across "
             f"{d['profiled']['kernels']} launches, so the step is host-bound.\n"]
    lines += _cat_table(d, d["unprofiled_step"]["median_ms"])
    for label, pf in p["prefill"].items():
        lines += ["", f"**Prefill** (`_admit` of one request, {label.replace('_', ' ')}, "
                  f"{pf['prompt_tokens']} tokens): **{pf['unprofiled_admit']['median_ms']:.1f} ms** median.\n"]
        lines += _cat_table(pf, pf["unprofiled_admit"]["median_ms"])
    return "\n".join(lines)


def microbench_section(path, doc):
    lines = [f"Source: [`{rel(path)}`]({rel(path)}) · R=64 sequences, 12 q-heads / 2 kv-heads, "
             f"head_dim 128, lengths ≤ 512; median of 5 × 50 calls\n",
             "| dtype | Triton kernel (ms) | gather+attend (ms) | SDPA, contiguous, enable_gqa (ms) | "
             "SDPA, contiguous, KV pre-expanded (ms) | vs gather+attend | vs best SDPA |",
             "|---|---|---|---|---|---|---|"]
    for dt, r in doc["microbench"]["results"].items():
        lines.append(f"| {dt} | {r['kernel']['median_ms']:.3f} | {r['gather_attend']['median_ms']:.2f} | "
                     f"{r['sdpa_contiguous_enable_gqa']['median_ms']:.3f} | "
                     f"{r['sdpa_contiguous_kv_expanded']['median_ms']:.3f} | "
                     f"{r['speedup_vs_gather_attend']:.0f}× | {r['speedup_vs_best_sdpa_contiguous']:.1f}× |")
    return "\n".join(lines)


# Fixed-P99 headline. Rule, set before the run: a latency budget is a multiple of the continuous
# engine's P99 end-to-end latency at the lowest offered rate (its near-unloaded latency). The
# headline is 3x; 2x and 5x are shown. At 2x static is near its floor at any load (waiting out one
# batch roughly doubles latency); at 5x both policies run near capacity. TTFT budgets are fixed
# seconds, since static's TTFT includes the wait for the running batch at any load.
P99_LATENCY_MULTIPLES, P99_HEADLINE_MULTIPLE = (2, 3, 5), 3
P99_TTFT_BUDGETS_S = (0.5, 1.0, 2.0)


def _throughput_at(points, budget):
    """points: [(rate, p99, tok/s)] by rising rate. Linear interpolation at the first crossing of
    the budget: (tok/s, how) where how is "at", "below the lowest rate" or "above the highest"."""
    if points[0][1] > budget:
        return None, "never meets it"
    for (r0, l0, t0), (r1, l1, t1) in zip(points, points[1:]):
        if l0 <= budget < l1:
            f = (budget - l0) / (l1 - l0)
            return t0 + f * (t1 - t0), "at"
    return points[-1][2], "at least"


# Added after the run: the ratio at more budgets near static's floor, to show how much it moves.
P99_SENSITIVITY_MULTIPLES = (1.8, 1.9, 2.2, 2.5)


def _ratio(ts, hs, tc, hc):
    """continuous / static at a budget. Both real crossings: the ratio. Static censored (its side is a
    floor) and continuous crossing: an upper bound. Continuous censored: no bound, because its top
    rates can be past its own capacity. Both censored: the ratio at the top rate tested."""
    if ts is None or tc is None:
        return "–"
    if hs == "at least":   # static's side is a floor
        return f"{tc / ts:.2f}× at the top rate" if hc == "at least" else f"≤ {tc / ts:.2f}×"
    if hc == "at least":
        # Not a lower bound: continuous's top rates can be past its own capacity, where its P99 in a
        # finite run is still under the budget only because the run ended.
        return f"{tc / ts:.2f}× (continuous under budget at every rate)"
    return f"{tc / ts:.2f}×"


def _latency_drift(rs):
    """Mean latency of the last third of arrivals ÷ the first third, mean over reps: about 1 (1.05
    at light load here) while the system keeps up, rising while its queue grows over the run."""
    out = []
    for x in rs:
        rec = sorted(x["records"], key=lambda q: q["arrival"])
        third = len(rec) // 3
        lat = lambda qs: statistics.mean(q["finish"] - q["arrival"] for q in qs)
        out.append(lat(rec[-third:]) / lat(rec[:third]))
    return statistics.mean(out)


def p99_section(path, doc):
    b = doc["benches"][0]
    c, g = b["config"], group(b["runs"])
    static, cont = "paged_kernel_static", "paged_kernel_graphs_bp_min4"
    rates = sorted(c["rates_req_s"])
    mean = lambda rs, f: statistics.mean(f(r["summary"]) for r in rs)
    curve = lambda rs_of: [(r, mean(rs_of(r), lambda s: s["latency_s"]["p99"]), mean(rs_of(r), lambda s: s["ttft_s"]["p99"]),
                            mean(rs_of(r), lambda s: s["throughput_tok_s"])) for r in rates]
    pts = {e: curve(lambda r: g[(r, e)]) for e in (static, cont)}
    # each rep's own curve (reps share arrival seeds across policies), for the spread of N
    rep_pts = [{e: curve(lambda r: [x for x in g[(r, e)] if x["rep"] == k]) for e in (static, cont)}
               for k in range(c["reps"])]
    lines = [f"Source: [`{rel(path)}`]({rel(path)}) · workload `{c['workload']}`, N={c['n']} per rate, Poisson, "
             f"B={c['max_batch_size']}, max_new_tokens={c['max_new_tokens']}, {c['reps']} reps, {doc['env']['gpu']}, "
             f"git `{doc['git']['sha'][:7]}`. Both policies run the same engine (kernel engine, CUDA graphs, batched "
             "prefill); `paged_kernel_static` admits only into an empty engine.\n",
             "| offered req/s | static tok/s | continuous tok/s | static P99 latency (s) | continuous P99 latency (s) | "
             "static ÷ continuous P99 latency | static P99 TTFT (s) | continuous P99 TTFT (s) | latency drift, last third ÷ first third: static / continuous |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rates:
        S, C = g[(r, static)], g[(r, cont)]
        f = lambda rs, k: fmt([x["summary"][k]["p99"] for x in rs], 2)
        lat = lambda rs: mean(rs, lambda s: s["latency_s"]["p99"])
        lines.append(f"| {r:g} | {fmt([x['summary']['throughput_tok_s'] for x in S])} | {fmt([x['summary']['throughput_tok_s'] for x in C])} | "
                     f"{f(S, 'latency_s')} | {f(C, 'latency_s')} | {lat(S) / lat(C):.2f}× | {f(S, 'ttft_s')} | {f(C, 'ttft_s')} | "
                     f"{_latency_drift(S):.2f} / {_latency_drift(C):.2f} |")
    top = rates[-1]
    S, C = g[(top, static)], g[(top, cont)]
    ph = lambda rs, k: statistics.mean(x["phases"][k] for x in rs)
    # decode rows per decode step: output tokens minus each request's first token (from prefill)
    occ = lambda rs: statistics.mean((x["summary"]["output_tokens"] - x["summary"]["requests"]) / x["phases"]["steps"] for x in rs)
    step = lambda rs: 1000 * ph(rs, "decode_retire_s") / ph(rs, "steps")
    dec = lambda rs: statistics.mean((x["summary"]["output_tokens"] - x["summary"]["requests"]) / x["phases"]["decode_retire_s"] for x in rs)
    lines += ["", f"Where the time goes at {top:g} req/s (both saturated, B={c['max_batch_size']} slots): static decodes "
              f"{occ(S):.1f} rows per step at {step(S):.1f} ms, continuous {occ(C):.1f} rows at {step(C):.1f} ms, so decode alone "
              f"runs {dec(C) / dec(S):.2f}× faster for continuous ({dec(S):.0f} vs {dec(C):.0f} tokens per decode-second). "
              f"Admission and prefill take {ph(S, 'admit_s'):.1f} s per run for static ({ph(S, 'admitting_steps'):.0f} admissions) and "
              f"{ph(C, 'admit_s'):.1f} s for continuous ({ph(C, 'admitting_steps'):.0f})."]
    unloaded = pts[cont][0][1]
    lines += ["", f"Continuous P99 latency at {rates[0]:g} req/s (the budget unit): {unloaded:.2f} s.", "",
              "| budget | static tok/s at budget | continuous tok/s at budget | continuous ÷ static | per rep |", "|---|---|---|---|---|"]
    tag = lambda k: (" (pre-registered headline)" if k == P99_HEADLINE_MULTIPLE else
                     " (pre-registered)" if k in P99_LATENCY_MULTIPLES else " (added after the run)")
    budgets = [(f"P99 latency ≤ {k:g}× = {k * unloaded:.2f} s{tag(k)}", 1, k * unloaded)
               for k in sorted(P99_LATENCY_MULTIPLES + P99_SENSITIVITY_MULTIPLES)] + \
              [(f"P99 TTFT ≤ {t:g} s (pre-registered)", 2, t) for t in P99_TTFT_BUDGETS_S]
    for label, col, budget in budgets:
        (ts, hs), (tc, hc) = (_throughput_at([(p[0], p[col], p[3]) for p in pts[e]], budget) for e in (static, cont))
        show = lambda t, h: "never meets it" if t is None else (f"{t:.0f} (top rate)" if h == "at least" else f"{t:.0f}")
        per = []
        for rp in rep_pts:
            (a, ha), (z, hz) = (_throughput_at([(p[0], p[col], p[3]) for p in rp[e]], budget) for e in (static, cont))
            per.append(_ratio(a, ha, z, hz).replace("× at the top rate", " (top rate)")
                       .replace("× (continuous under budget at every rate)", " †").replace("×", ""))
        lines.append(f"| {label} | {show(ts, hs)} | {show(tc, hc)} | {_ratio(ts, hs, tc, hc)} | {', '.join(per)} |")
    lines += ["", "† continuous under budget at every rate. Not a lower bound: at its top rates continuous is past its own "
              f"capacity (mean latency drift {_latency_drift(g[(rates[-2], cont)]):.2f} and {_latency_drift(g[(rates[-1], cont)]):.2f} "
              f"at {rates[-2]:g} and {rates[-1]:g} req/s), where a finite run's P99 stays under the budget only because the run ends."]
    return "\n".join(lines)


def sampler_section(path, doc):
    m = doc["sampler_microbench"]
    c = m["config"]
    lines = [f"Source: [`{rel(path)}`]({rel(path)}) · bf16 logits over {c['vocab']:,} columns (std {c['logit_std']:g}), "
             f"{doc['env']['gpu']}, git `{doc['git']['sha'][:7]}`; median of 5 × 50 calls. Old path: fp32 copy, divide by "
             "a temperature tensor, log_softmax, argmax, gather. K4: one pass per row.\n",
             "| rows | old path (ms) | K4 kernel (ms) | speedup | argmax identical | max \\|logprob error\\| | rows with a tied max |",
             "|---|---|---|---|---|---|---|"]
    for R, r in m["results"].items():
        lines.append(f"| {R} | {r['old_ms']['median_ms']:.3f} | {r['kernel_ms']['median_ms']:.3f} | {r['speedup']:.1f}× | "
                     f"{'yes' if r['ids_equal'] else '**no**'} | {r['lp_max_abs_err']:.1e} | {r['rows_with_tied_max']} |")
    return "\n".join(lines)


def measurements_section(path, doc):
    m = doc["pytest"]["measurements"]
    lines = [f"Source: [`{rel(path)}`]({rel(path)})\n",
             "| check | measured | tolerance |", "|---|---|---|"]
    for k, label in [("test_k0_softmax", "K0 softmax, fp32"), ("test_k1_flash_decode", "K1 flash-decode, fp32"),
                     ("test_k2_paged_decode", "K2 paged, fp32"), ("test_k3_batched_gqa_fp32", "K3 batched+GQA, fp32")]:
        lines.append(f"| {label} | max abs err {m[k]['max_abs']:.1e} | atol {m[k]['atol']:g} |")
    b = m["test_k3_bf16_vs_fp32_reference"]
    lines.append(f"| K3 bf16 vs fp32 math on the same inputs | max abs {b['kernel']['max_abs']:.4f} "
                 f"(bf16 SDPA: {b['sdpa_bf16']['max_abs']:.4f}); max elementwise rel "
                 f"{b['kernel_max_elementwise_rel']:.5f} | rel ≤ 2⁻⁷; abs ≤ 1.25× SDPA's |")
    c = m["test_k3_bf16_tolerance_catches_a_wrong_block"]
    lines.append(f"| negative control: one wrong block-table entry | rel {c['max_elementwise_rel_with_wrong_block']:.1f} | must exceed 2⁻⁷ |")
    if "test_k5_bf16_vs_fp32_reference[2]" in m:
        k5 = m["test_k5_bf16_vs_fp32_reference[2]"]
        lines.append(f"| K5 bf16 vs fp32 math on the same inputs (2-block tiles) | max abs {k5['kernel']['max_abs']:.4f}, mean "
                     f"{k5['kernel']['mean_abs']:.2e} (bf16 SDPA: {k5['sdpa_bf16']['max_abs']:.4f}, {k5['sdpa_bf16']['mean_abs']:.2e}); "
                     f"max elementwise rel {k5['kernel_max_elementwise_rel']:.3f} (SDPA {k5['sdpa_max_elementwise_rel']:.3f}) | "
                     f"each ≤ 1.25× SDPA's |")
        c5 = m["test_k5_bf16_tolerance_catches_a_wrong_block"]
        lines.append(f"| K5 negative control: one wrong block-table entry | max abs {c5['max_abs_with_wrong_block']:.2f} | "
                     f"must exceed 1.25× SDPA's {c5['sdpa_max_abs']:.4f} |")
    # files before K5 hold one unparametrized logits test (K3)
    for kernel, key in (("K3", "test_decode_logits_vs_hf"), ("K3", "test_decode_logits_vs_hf[k3]"),
                        ("K5", "test_decode_logits_vs_hf[k5]")):
        if key not in m:
            continue
        lg = m[key]
        e, mn, t1 = lg["max_abs_logit_err"], lg["mean_abs_logit_err"], lg["top1_agreement"]
        lines.append(f"| decode logits through {kernel}, {lg['n_prompts']} prompts × {lg['n_steps']} steps: kernel vs HF bf16 | "
                     f"max {e['kernel_vs_hf16']:.3f}, mean {mn['kernel_vs_hf16']:.4f}, top-1 {100 * t1['top1_kernel_eq_hf16']:.1f}% | (reported) |")
        lines.append(f"| … kernel vs fp32 / HF bf16 vs fp32 | max {e['kernel_vs_fp32']:.3f} / {e['hf16_vs_fp32']:.3f}; "
                     f"mean {mn['kernel_vs_fp32']:.4f} / {mn['hf16_vs_fp32']:.4f}; top-1 {100 * t1['top1_kernel_eq_fp32']:.2f}% / "
                     f"{100 * t1['top1_hf16_eq_fp32']:.2f}% | kernel ≤ 1.25× HF bf16's error; top-1 ≥ HF bf16's − 2 pts |")
    if "test_gqa_attention_engine_vs_k3" in m:
        g = m["test_gqa_attention_engine_vs_k3"]
        gaps = sorted({r.get("ref_logit_gap") for r in g["per_prompt"] if r["first_divergence"] is not None})
        lines.append(f"| greedy, K5 engine vs K3 engine, {g['n_prompts']} prompts, B={g['batch']}, cap {g['cap']} | "
                     f"{g['identical']}/{g['n_prompts']} identical; divergences at reference logit gaps {gaps} | gap ≤ 2 bf16 ulps of the logit |")
    t = m["test_t2b_kernel_engine_vs_scheduler"]
    div = [r for r in t["per_prompt"] if r["first_divergence"] is not None]
    lines.append(f"| T2b greedy, kernel engine vs scheduler.py, {t['n_prompts']} prompts, B={t['batch']}, cap {t['cap']} | "
                 f"{t['identical']}/{t['n_prompts']} identical; {t['tokens_before_first_divergence']}/{t['tokens_compared']} "
                 f"tokens before first divergence; divergences at positions "
                 f"{sorted(r['first_divergence'] for r in div)} with reference logit gaps "
                 f"{sorted({r.get('ref_logit_gap') for r in div})} | gap ≤ 2 bf16 ulps of the logit |")
    return "\n".join(lines)


def tests_section(path, doc):
    lines = [f"Source: [`{rel(path)}`]({rel(path)})\n", "| test | outcome | seconds |", "|---|---|---|"]
    tests = doc["pytest"]["outcomes"] if "pytest" in doc else doc["outcomes"]
    for k, v in tests.items():
        lines.append(f"| `{k}` | {v['outcome']} | {v['duration_s']} |")
    return "\n".join(lines)


def paging_section(path, doc):
    lines = [f"Source: [`{rel(path)}`]({rel(path)}) · {doc['config']['kind']}; "
             f"{doc['config']['n_sequences']} sequences, budget {doc['config']['n_blocks']} blocks × 16 tokens\n",
             "| mix | contiguous concurrent | paged concurrent | ratio | contiguous util | paged util |",
             "|---|---|---|---|---|---|"]
    for m in doc["mixes"]:
        lines.append(f"| {m['label']} | {m['contiguous']['concurrent']} | {m['paged']['concurrent']} | "
                     f"{m['concurrency_ratio']:.2f}× | {100 * m['contiguous']['utilization']:.1f}% | "
                     f"{100 * m['paged']['utilization']:.1f}% |")
    return "\n".join(lines)


def mismatch_section(path, doc):
    m = doc["mismatch"]
    c, t, tm = m["config"], m["tokens"], m["timing"]
    lines = [f"Source: [`{rel(path)}`]({rel(path)}) · `{c['workload']}`, {c['n_prompts']} prompts × {c['group_size']} "
             f"samples, B={c['max_batch_size']}, max_new_tokens={c['max_new_tokens']}, T={c['temperature']}, "
             f"top_p={c['top_p']}, {t['output_tokens']} output tokens, {doc['env']['gpu']}, git `{doc['git']['sha'][:7]}`. "
             f"delta = engine logprob − teacher-forced HF logprob; ratio = exp(delta); "
             f"rollout {tm['rollout_s']:.0f} s, recompute {tm['recompute_s']:.0f} s\n",
             "| trainer | mean delta | mean \\|delta\\| | p50 | p90 | p99 | p99.9 | max | ratio p0.1% | p1% | p50% | p99% | p99.9% | ratio outside [0.8, 1.2] |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in m["trainer"].items():
        a, r = s["abs_quantiles"], s["ratio_quantiles"]
        lines.append(f"| {name} ({s['dtype'].removeprefix('torch.')}) | {s['mean']:.2e} | {s['mean_abs']:.2e} | "
                     f"{a['0.5']:.1e} | {a['0.9']:.1e} | {a['0.99']:.1e} | {a['0.999']:.1e} | {s['max_abs']:.2e} | "
                     f"{r['0.001']:.4f} | {r['0.01']:.4f} | {r['0.5']:.4f} | {r['0.99']:.4f} | {r['0.999']:.4f} | "
                     f"{100 * s['frac_ratio_outside_clip']:.3f}% |")
    lines += ["", "| trainer | slice | tokens | mean \\|delta\\| | p99 \\|delta\\| |", "|---|---|---|---|---|"]
    for name, s in m["trainer"].items():
        for kind in ("by_position", "by_source"):
            for label, b in s[kind].items():
                if b:
                    lines.append(f"| {name} | {label} | {b['n']} | {b['mean_abs']:.2e} | {b['p99_abs']:.2e} |")
    lines += ["", "| trainer | per-sequence summed delta: mean | mean \\|sum\\| | p50 \\|sum\\| | p90 | p99 | max \\|sum\\| |",
              "|---|---|---|---|---|---|---|"]
    for name, s in m["trainer"].items():
        p, a = s["per_sequence_sum"], s["per_sequence_sum"]["abs_quantiles"]
        lines.append(f"| {name} | {p['mean']:.2e} | {p['mean_abs']:.2e} | {a['0.5']:.1e} | {a['0.9']:.1e} | "
                     f"{a['0.99']:.1e} | {p['max_abs']:.2e} |")
    if all("rank_flips" in s for s in m["trainer"].values()):
        lines += ["", "| trainer | sampled token's rank differs | top-1 differs | sampled token was the engine's top-1, not the trainer's |",
                  "|---|---|---|---|"]
        for name, s in m["trainer"].items():
            f = s["rank_flips"]
            lines.append(f"| {name} | {100 * f['rank_differs']:.2f}% | {100 * f['top1_differs']:.2f}% | "
                         f"{100 * f['sampled_engine_top1_not_trainer_top1']:.2f}% |")
        lines += ["", "Rank = how many logits are strictly greater; bf16 logits tie often, so against the fp32 trainer "
                  "some rank differences are ties resolving. The rollout time includes reading the engine's ranks."]
    b = m["batch_composition"]
    div = sorted(x for x in b["first_divergence_positions"] if x is not None)
    lines += ["", f"**Batch composition**: the same {b['n_sequences']} seeded sequences at B={b['big_batch']} and "
              f"B={b['small_batch']}. {b['n_identical']}/{b['n_sequences']} produce identical tokens; the rest first "
              f"diverge at positions {div}. Over the {b['tokens_compared']}/{b['tokens_total']} tokens before each "
              f"divergence, engine logprobs differ by mean {b['mean_abs']:.2e}, p99 {b['p99_abs']:.2e}, max {b['max_abs']:.2e}."]
    return "\n".join(lines)


def grpo_section(path, doc):
    g = doc["grpo"]
    c, log, evals = g["config"], g["log"], g["evals"]
    lines = [f"Source: [`{rel(path)}`]({rel(path)}) · {c['steps']} steps × {c['n_prompts']} GSM8K train prompts × "
             f"{c['group']} samples (T=1), max_new_tokens={c['cap']}, LoRA r={c['rank']} α={c['alpha']} on q/k/v/o/gate/up/down, "
             f"AdamW lr={c['lr']}, clip {c['clip']}, no KL, {doc['env']['gpu']}, git `{doc['git']['sha'][:7]}`, "
             + (f"{doc['container_s'] / 60:.0f} GPU-min in one container. " if g.get("resumed_from") == 0
                else f"{doc['container_s'] / 60:.0f} GPU-min. " if "resumed_from" not in g
                else f"resumed from step {g['resumed_from']}; training loop {g['loop_s'] / 60:.0f} min across containers. ")
             + f"Eval: greedy on {evals[0]['n']} fixed GSM8K test problems; strict = "
             f"final line `#### <number>` and the number is right, lenient = last number in the answer is right.\n",
             "| step | strict acc | lenient acc | format rate | mean answer tokens | hit cap |", "|---|---|---|---|---|---|"]
    for e in evals:
        lines.append(f"| {e['step']} | {e['strict_acc']:.3f} | {e['lenient_acc']:.3f} | {e['format_rate']:.3f} | "
                     f"{e['mean_output_tokens']:.0f} | {e['hit_cap']} |")
    first, last = evals[0], evals[-1]
    if "records" in first and "records" in last:
        before = {r["id"]: r for r in first["records"]}
        lines.append("")
        for key in ("strict", "lenient"):
            fixed = sum(1 for r in last["records"] if r[key] and not before[r["id"]][key])
            broke = sum(1 for r in last["records"] if not r[key] and before[r["id"]][key])
            z = (fixed - broke) / (fixed + broke) ** 0.5 if fixed + broke else 0.0
            lines.append(f"{key.capitalize()}, step {first['step']} to {last['step']} on the same problems: {fixed} "
                         f"wrong became right, {broke} right became wrong (McNemar z = {z:.1f}).  ")
    lines += ["", "| steps | train reward | groups with one reward | answer tokens | engine−trainer mean \\|Δlogp\\| | "
              f"ratio outside [{1 - c['clip']:g}, {1 + c['clip']:g}] | grad norm | rollout s | train s | peak GPU GB |", "|---|---|---|---|---|---|---|---|---|---|"]
    k = max(1, len(log) // 10)
    for i in range(0, len(log), k):
        w = log[i:i + k]
        # steps where every group had one reward train nothing and carry no loss statistics
        avg = lambda key: sum(x[key] for x in w if key in x) / max(1, sum(key in x for x in w))
        lines.append(f"| {w[0]['step']}–{w[-1]['step']} | {avg('reward_mean'):.3f} | {avg('groups_all_same'):.1f}/{c['n_prompts']} | "
                     f"{avg('mean_output_tokens'):.0f} | {avg('mismatch_mean_abs'):.4f} | {100 * avg('clip_frac'):.2f}% | "
                     f"{avg('grad_norm'):.3f} | {avg('rollout_s'):.1f} | {avg('train_s'):.1f} | "
                     f"{max(x['peak_gpu_mb'] or 0 for x in w) / 1024:.1f} |")
    return "\n".join(lines)


def first_token_section(path, doc):
    f = doc["first_token"]
    c = f["config"]
    lines = [f"Source: [`{rel(path)}`]({rel(path)}) · {c['n_prompts']} GSM8K test prompts with the system prompt, "
             f"{doc['env']['gpu']}, git `{doc['git']['sha'][:7]}`. Each path's first-token log-softmax against a reference "
             f"(fp32 alone, or the bf16 trainer): \\|Δ\\| at one token per prompt sampled from the fp32 distribution, "
             f"\\|Δ\\| at the reference's argmax, and total variation.\n",
             "| path | vs | mean \\|Δ\\| sampled | p90 | max | mean \\|Δ\\| argmax | mean TV |", "|---|---|---|---|---|---|---|"]
    for ref, block in (("fp32 alone", f["vs_fp32"]), ("trainer (bf16)", f["vs_trainer"])):
        for name, s in block.items():
            lines.append(f"| {name} | {ref} | {s['sampled_mean_abs']:.4f} | {s['sampled_abs_q']['0.9']:.4f} | "
                         f"{s['sampled_max_abs']:.4f} | {s['argmax_mean_abs']:.4f} | {s['tv_mean']:.4f} |")
    if "paired_vs_alone_against_fp32" in f:
        lines += ["", "Distance to fp32, each path minus prefilling alone, paired per prompt: " +
                  ", ".join(f"{k} {v['diff']:+.4f} ± {v['se']:.4f}" for k, v in f["paired_vs_alone_against_fp32"].items()) + "."]
    e = f["entropy_curve"]
    sizes = e.get("prefill_batch_sizes")
    lines += ["", f"Rollout ({e['sequences']} sequences, {e['tokens']} tokens, T=1"
              + (f", prefill batches of {sorted(set(sizes), reverse=True)} prompts, {sizes.count(1)} of {len(sizes)} alone" if sizes else "")
              + f"): engine−trainer mean \\|Δ\\| {e['token0']['mean_abs']:.4f} at token 0 (mean entropy "
              f"{e['token0']['mean_entropy']:.2f} nats), {e['decode']['mean_abs']:.4f} for decode tokens (mean entropy "
              f"{e['decode']['mean_entropy']:.2f})."]
    if e.get("matched"):
        m = e["matched"]
        lines += ["", f"Entropy-matched, per prompt ({m['prompts']} prompts; a group's samples share one prefill): token 0 "
                  f"observed {m['observed']:.4f} vs {m['predicted']:.4f} predicted from decode tokens of the same entropy, "
                  f"difference {m['diff']:+.4f}" + (f" ± {m['diff_se']:.4f} (standard error)" if m["diff_se"] is not None else "") + ".", "",
                  "| entropy (nats) | token 0: n | prompts | mean entropy | mean \\|Δ\\| | decode: n | mean entropy | mean \\|Δ\\| |",
                  "|---|---|---|---|---|---|---|---|"]
        fmt = lambda v, d=4: f"{v:.{d}f}" if v is not None else "–"
        for b in e["bins"]:
            hi = f"{b['entropy_hi']:.2f}" if b["entropy_hi"] is not None else "∞"
            t, d = b["token0"], b["decode"]
            lines.append(f"| {b['entropy_lo']:.2f}–{hi} | {t['n']} | {t['prompts']} | {fmt(t['mean_entropy'], 2)} | "
                         f"{fmt(t['mean_abs'])} | {d['n']} | {fmt(d['mean_entropy'], 2)} | {fmt(d['mean_abs'])} |")
    return "\n".join(lines)


def _padded(records, budget=8192):
    """(padded tokens, forwards) the kernel engine's prefill ran for these records, replaying
    PagedKernelEngine._admit: the requests admitted in one step (same first-token stamp) are
    sorted by length and split into left-padded forwards of at most prefill_batch_tokens (8192)."""
    steps = {}
    for r in records:
        steps.setdefault(r["first"], []).append(r["prompt_tokens"])
    padded = forwards = 0
    for lens in steps.values():
        group = []
        for x in sorted(lens):
            if group and (len(group) + 1) * x > budget:
                padded, forwards, group = padded + len(group) * group[-1], forwards + 1, []
            group.append(x)
        padded, forwards = padded + len(group) * group[-1], forwards + 1
    return padded, forwards


def _mine(engines):
    """The kernel-engine variants of a vLLM-round file: every engine that is not vLLM."""
    return [e for e in engines if not e.startswith("vllm_")]


def _prefill_lines(doc):
    """Prefill cost per token on both sides: the engine's per token run (padding included; in-run
    and prefill-only), vLLM's per real token (prefill-only pass, which has no padding). Files with
    the engine's prefill log give its counts; older ones replay its admission rule."""
    lines = ["| B | pass | side | admissions | forwards | prefill tokens | × real | prefill s | µs per prefill token |",
             "|---|---|---|---|---|---|---|---|---|"]
    for b in doc["benches"]:
        c = b["config"]
        kind = "run" if c["max_new_tokens"] > 1 else "prefill-only"
        for e, rs in ((e, rs) for (rate, e), rs in group(b["runs"]).items()):
            r = rs[0]
            real = sum(x["prompt_tokens"] for x in r["records"])
            if "phases" in r and "mixed_steps" in r["phases"]:
                # prefill rides decode steps: in-run it is not separable; a prefill-only pass is all prefill
                t = r["summary"]["span_s"] if kind == "prefill-only" else None
                lines.append(f"| {c['max_batch_size']} | {kind} | {e} (rides decode steps) | – | {len(r['phases']['mixed_steps'])} steps | "
                             f"{real:,} | 1.00 | " + (f"{t:.1f} | {1e6 * t / real:.0f} |" if t else "– | – |"))
            elif "phases" in r:
                ph = r["phases"]
                if "prefill_forwards" in ph:
                    run, fw, how = ph["prefill_tokens_run"], len(ph["prefill_forwards"]), "logged"
                else:
                    (run, fw), how = _padded(r["records"]), "replayed"
                t = ph["admit_s"]
                lines.append(f"| {c['max_batch_size']} | {kind} | {e} ({how}) | {ph['admitting_steps']} | {fw} | "
                             f"{run:,} | {run / real:.2f} | {t:.1f} | {1e6 * t / run:.0f} |")
            elif kind == "prefill-only" and e == "vllm_shipped":
                t = r["summary"]["span_s"]
                lines.append(f"| {c['max_batch_size']} | {kind} | {e} (unpadded) | – | – | {real:,} | 1.00 | {t:.1f} | {1e6 * t / real:.0f} |")
    return lines


FORWARD_BUCKETS = (256, 512, 1024, 2048, 4096, 8192)


def _forward_cost_lines(doc):
    """The engine's logged prefill forwards (every in-run rep), bucketed by tokens run: the
    median time per forward where few tokens run is the per-forward floor."""
    fws = {}
    for b in doc["benches"]:
        if b["config"]["max_new_tokens"] == 1:
            continue
        for r in b["runs"]:
            for f in r.get("phases", {}).get("prefill_forwards", []):
                fws.setdefault((b["config"]["max_batch_size"], r["engine"]), []).append(f)
    if not fws:
        return []
    lines = ["| B | engine | tokens run per forward | forwards | median ms per forward | median µs per token run |",
             "|---|---|---|---|---|---|"]
    for (B, e), fs in sorted(fws.items()):
        lo = 0
        for hi in FORWARD_BUCKETS:
            sel = [f for f in fs if lo < f[0] <= hi]
            if sel:
                lines.append(f"| {B} | {e} | {lo + 1}–{hi} | {len(sel)} | {1e3 * statistics.median(f[2] for f in sel):.1f} | "
                             f"{1e6 * statistics.median(f[2] / f[0] for f in sel):.0f} |")
            lo = hi
    return lines


def _gap_split(full, prefill):
    """Engine vs vLLM shipped run-time gap: prefill (the engine's in-run admission time minus
    vLLM's prefill-only pass) and decode (the rest). vLLM's chunked prefill shares steps with
    decode, so its in-run prefill cost is unmeasured; this assumes it equals its prefill-only
    pass (it could be lower, riding on decode steps, or higher, off the full CUDA graph)."""
    out = []
    span = lambda rs: statistics.mean(r["summary"]["span_s"] for r in rs)
    for b in full:
        B, g = b["config"]["max_batch_size"], group(b["runs"])
        ship = g[(None, "vllm_shipped")]
        vpf = span(prefill[B][(None, "vllm_shipped")])
        steps = statistics.mean(r["vllm_stats"]["engine_steps"] for r in ship)
        for e in _mine(b["config"]["engines"]):
            mine = g[(None, e)]
            gap = span(mine) - span(ship)
            if "mixed_steps" in mine[0]["phases"]:
                # its prefill rides decode steps, like vLLM's: no in-run prefill time to split off
                out.append(f"B={B}, {e}: gap {gap:.1f} s (prefill rides decode steps, not separable)")
                continue
            pf = statistics.mean(r["phases"]["admit_s"] for r in mine) - vpf
            out.append(f"B={B}, {e}: gap {gap:.1f} s = prefill {pf:.1f} s ({100 * pf / gap:.0f}%) + decode {gap - pf:.1f} s "
                       f"({100 * (gap - pf) / gap:.0f}%)")
        out.append(f"B={B}: vLLM decode ≈ {1000 * (span(ship) - vpf) / steps:.1f} ms per step")
    return ("Gap split, assuming vLLM's in-run prefill costs what its prefill-only pass does (unmeasured; the "
            "error could go either way): " + "; ".join(out) + ".")


def vllm_section(path, doc):
    """The kernel engine against real vLLM: headline ratios, then where each side's time goes."""
    v = doc["vllm"]
    full = [b for b in doc["benches"] if b["config"]["max_new_tokens"] > 1]
    prefill = {b["config"]["max_batch_size"]: group(b["runs"]) for b in doc["benches"] if b["config"]["max_new_tokens"] == 1}
    mean = lambda rs, f: statistics.mean(f(r) for r in rs)
    tp = lambda rs: mean(rs, lambda r: r["summary"]["throughput_tok_s"])
    lines = [f"vLLM {v['version']} on {v['env']['gpu']} (torch {v['env']['torch']}), engine-side torch "
             f"{doc['env']['torch']}. GPU-minutes for the whole job, both containers: {doc['container_s'] / 60:.1f}.\n",
             "| B | engine | engine tok/s | vLLM shipped | vLLM matched | engine ÷ shipped | engine ÷ matched | output tokens: engine / shipped / matched |",
             "|---|---|---|---|---|---|---|---|"]
    for b in full:
        g, B = group(b["runs"]), b["config"]["max_batch_size"]
        ship, match = g[(None, "vllm_shipped")], g[(None, "vllm_matched")]
        for e in _mine(b["config"]["engines"]):
            mine = g[(None, e)]
            toks = [mean(rs, lambda r: r["summary"]["output_tokens"]) for rs in (mine, ship, match)]
            off = max(abs(t / toks[0] - 1) for t in toks[1:])
            lines.append(f"| {B} | {e} | {fmt([r['summary']['throughput_tok_s'] for r in mine])} | "
                         f"{fmt([r['summary']['throughput_tok_s'] for r in ship])} | {fmt([r['summary']['throughput_tok_s'] for r in match])} | "
                         f"{100 * tp(mine) / tp(ship):.0f}% | {100 * tp(mine) / tp(match):.0f}% | "
                         + " / ".join(f"{t:,.0f}" for t in toks) + (f" (**differ by {100 * off:.1f}%**)" if off > 0.02 else "") + " |")
    lines += ["", "| B | side | run (s) | of which admission + prefill (s) | engine steps | ms per step | TPOT p50 (ms) | prefill-only pass (s) | prompt tokens served from prefix cache |",
              "|---|---|---|---|---|---|---|---|---|"]
    for b in full:
        g, B = group(b["runs"]), b["config"]["max_batch_size"]
        for e in b["config"]["engines"]:
            rs = g[(None, e)]
            steps = mean(rs, lambda r: r["phases"]["steps"] if "phases" in r else r["vllm_stats"]["engine_steps"])
            span = mean(rs, lambda r: r["summary"]["span_s"])
            cached = mean(rs, lambda r: r["vllm_stats"]["prompt_tokens_cached"]) if "vllm_stats" in rs[0] else 0
            pf = prefill.get(B, {}).get((None, e))
            pf_s = f"{mean(pf, lambda r: r['summary']['span_s']):.1f}" if pf else "–"
            # vLLM's chunked prefill shares steps with decode, so only the engine's prefill is separable
            admit = f"{mean(rs, lambda r: r['phases']['admit_s']):.1f}" if "phases" in rs[0] else "mixed into steps"
            lines.append(f"| {B} | {e} | {span:.1f} | {admit} | {steps:,.0f} | {1000 * span / steps:.1f} | "
                         f"{1000 * mean(rs, lambda r: r['summary']['tpot_s']['p50']):.1f} | {pf_s} | {cached:,.0f} |")
    forwards = _forward_cost_lines(doc)
    lines += ["", _gap_split(full, prefill), "", "Prefill cost per token (rep 0; tokens run are the engine's logged "
              "counts, or its admission rule replayed over the requests each step admitted in files without them):", "",
              *_prefill_lines(doc), ""]
    if forwards:
        lines += ["Cost of one prefill forward by tokens run (every in-run rep), from the engine's prefill log:", "",
                  *forwards, ""]
    lines += ["vLLM settings (requested, then as vLLM resolved them):", ""]
    for k, s in v["settings"].items():
        sampling = f", sampling `{json.dumps(s['sampling'])}`" if "sampling" in s else ", sampling: greedy, no logprobs"
        lines.append(f"- `{k}`: `{json.dumps(s['args'])}` → `{json.dumps(s['resolved'])}`{sampling}")
    lines += ["", "Every run of both sides, including the prefill-only passes (max_new_tokens=1). Peak MB is not "
              "comparable across sides: the engine's is torch.cuda.max_memory_allocated(), vLLM's is the driver's "
              "device-wide usage after the pass (its model runs in another process).", "", bench_table(path, doc)]
    return "\n".join(lines)


def mixed_section(path, doc, base="paged_kernel_graphs_packed_gqa_rule"):
    """bench_table, then each mixed variant against the default engine in the same rep (same
    arrivals): tok/s change, P99 TPOT and P99 TTFT, mean ± std over reps."""
    lines = [bench_table(path, doc)]
    for b in doc["benches"]:
        c, g = b["config"], group(b["runs"])
        for rate in sorted({k[0] for k in g}, key=lambda x: -1 if x is None else x):
            ref = {r["rep"]: r["summary"] for r in g.get((rate, base), [])}
            for e in c["engines"]:
                if e == base or (rate, e) not in g:
                    continue
                reps = [(r["summary"], ref[r["rep"]]) for r in g[(rate, e)] if r["rep"] in ref]
                tp = [100 * (x["throughput_tok_s"] / y["throughput_tok_s"] - 1) for x, y in reps]
                tpot = [(1e3 * x["tpot_s"]["p99"], 1e3 * y["tpot_s"]["p99"]) for x, y in reps]
                ttft = [(x["ttft_s"]["p99"], y["ttft_s"]["p99"]) for x, y in reps]
                load = "closed loop" if rate is None else f"{rate} req/s"
                lines.append(f"B={c['max_batch_size']}, {load}, `{e}` vs `{base}`: tok/s {fmt(tp, 1)}% · "
                             f"P99 TPOT {fmt([a for a, _ in tpot])} vs {fmt([b for _, b in tpot])} ms · "
                             f"P99 TTFT {fmt([a for a, _ in ttft], 2)} vs {fmt([b for _, b in ttft], 2)} s  ")
    return "\n".join(lines) + "\n"


def main():
    for title, prefix, render in [
        ("Legacy configuration", "bench_legacy", bench_table),
        ("Closed loop, N=1000", "bench_closed", bench_table),
        ("Open loop", "bench_open", bench_table),
        ("Open loop, kernel engine admission policy", "bench_open_kernel", bench_table),
        ("Batch-size sweep", "bench_batch_sweep", bench_table),
        ("Prompt sharing, GRPO-shaped rollout", "bench_rl_sharing", bench_table),
        ("GRPO on GSM8K", "bench_grpo", grpo_section),
        ("GRPO-shaped rollout, sampled", "bench_rl_rollout", bench_table),
        ("Engine vs trainer logprob mismatch", "bench_mismatch", mismatch_section),
        ("First-token mismatch: where it comes from", "bench_first_token", first_token_section),
        ("Continuous vs static at a fixed P99 latency (same engine)", "bench_p99", p99_section),
        ("Kernel engine vs vLLM", "bench_vllm", vllm_section),
        ("Whole prompts riding on decode steps (stage 3a)", "bench_mixed", mixed_section),
        ("Prompts split across decode steps through K6 (stage 3b)", "bench_split", mixed_section),
        ("Kernel engine profile", "bench_profile", profile_section),
        ("Kernel microbenchmark", "bench_microbench", microbench_section),
        ("Greedy sampler: K4 kernel vs the torch path", "bench_sampler_microbench", sampler_section),
        ("GPU tests", "bench_tests", tests_section),
        ("Numerical checks (GPU)", "bench_tests", measurements_section),
        ("CPU tests", "tests_cpu", tests_section),
        ("Paging accounting", "paging_experiment", paging_section),
    ]:
        path, doc = latest(prefix)
        if doc:
            print(f"### {title}\n\n{render(path, doc)}\n")


if __name__ == "__main__":
    main()
