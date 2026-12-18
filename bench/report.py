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
    files = sorted(glob.glob(os.path.join(RES, f"{prefix}_*.json")))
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


def bench_table(path, doc):
    lines = []
    for b in doc["benches"]:
        c = b["config"]
        lines.append(f"Source: [`{rel(path)}`]({rel(path)}) · workload `{c['workload']}`, N={c['n']}, "
                     f"B={c['max_batch_size']}, max_new_tokens={c['max_new_tokens']}, {c['reps']} reps, "
                     f"{c['dtype']}, greedy, {doc['env']['gpu']}, git `{doc['git']['sha'][:7]}`\n")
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
        out.append(f"{e} vs static: throughput {fmt(tp, 2)}×, latency P99 {fmt(p99, 2)}× lower")
    return "  \n".join(out)


def profile_section(path, doc):
    p = doc["profile"]
    d = p["decode_step"]
    lines = [f"Source: [`{rel(path)}`]({rel(path)}) (trace: `{rel(path).replace('.json', '.decode_step.trace.json.gz')}`)\n",
             f"Decode step, B={d['rows']} rows: **{d['unprofiled_step']['median_ms']} ms** median unprofiled "
             f"(scheduler.py, same batch: {p['scheduler_decode_step_same_batch']['median_ms']} ms). "
             f"GPU busy {d['gpu_busy_ms']} ms of a {d['profiled_wall_ms']} ms profiled step; "
             f"{d['gpu_kernel_launches']} kernel launches.\n",
             "| host time (profiled step) | ms | share |", "|---|---|---|"]
    tot = d["profiled_wall_ms"]
    for k, v in d["host_ms_by_category"].items():
        lines.append(f"| {k} | {v:.2f} | {100 * v / tot:.0f}% |")
    lines += ["", "| GPU time by kernel class | ms |", "|---|---|"]
    for k, v in d["gpu_ms_by_kernel_class"].items():
        lines.append(f"| {k} | {v:.2f} |")
    for label, pf in p["prefill"].items():
        lines += ["", f"Prefill (`_admit`, one request, {label.replace('_', ' ')}: {pf['prompt_tokens']} tokens): "
                  f"**{pf['unprofiled_admit']['median_ms']} ms** median unprofiled.",
                  "", "| host time | ms | share |", "|---|---|---|"]
        for k, v in pf["host_ms_by_category"].items():
            lines.append(f"| {k} | {v:.2f} | {100 * v / pf['profiled_wall_ms']:.0f}% |")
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


def main():
    for title, prefix, render in [
        ("Legacy configuration", "bench_legacy", bench_table),
        ("Closed loop, N=1000", "bench_closed", bench_table),
        ("Open loop", "bench_open", bench_table),
        ("Kernel engine profile", "bench_profile", profile_section),
        ("GPU tests", "bench_tests", tests_section),
        ("CPU tests", "tests_cpu", tests_section),
        ("Paging accounting", "paging_experiment", paging_section),
    ]:
        path, doc = latest(prefix)
        if doc:
            print(f"### {title}\n\n{render(path, doc)}\n")


if __name__ == "__main__":
    main()
