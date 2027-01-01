"""Predict what min_admit does to the kernel engine's closed-loop run, on CPU, before measuring it.

    python bench/min_admit_sim.py [bench/results/bench_vllm_<stamp>.json]
    python bench/min_admit_sim.py --chunked [--whole] [bench/results/bench_mixed_step_<stamp>.json]   (see below)
    python bench/min_admit_sim.py --split bench/results/bench_mixed_step_<stamp>.json                (stage 3b)
    python bench/min_admit_sim.py --smoke bench/results/bench_smoke_split_<stamp>.json <mixed_step JSON>   (3b smoke gate)

Replays PagedKernelEngine's schedule: B slots; the requests in submission order with the output
lengths the recorded run produced; each step admits FIFO into free slots when nothing runs or at
least min(min_admit, queue) slots are free (_admit), packs the admitted prompts into forwards of
at most 2048 real tokens, then runs one decode step over every running row and retires rows that
reached their length. A request's first token comes from its prefill, so n output tokens take
n - 1 decode steps.

Time model, from the recorded K5 run:
- a prefill forward costs max(F, c1 * tokens), fitted to its logged (tokens, seconds) forwards;
- a decode step costs the measured mean (decode_retire_s / steps). Fewer running rows make a step
  a little cheaper, so the range's other end scales each step by (a + b * rows) / (a + b * B),
  with a, b from the Dec 18 batch sweep (20.7 ms at 32 rows, 24.8 at 64).
Output lengths are held fixed; a different batch composition changes bf16 results and so, for a
few requests, their length.
"""
import glob
import json
import statistics
import sys

BUDGET = 2048
VARIANT = "paged_kernel_graphs_packed_gqa"
SWEEP_A, SWEEP_B = 20.7 - 32 * (24.8 - 20.7) / 32, (24.8 - 20.7) / 32   # ms, ms per row


def packed(lens, budget=BUDGET):
    groups, g = [], []
    for x in sorted(lens):
        if g and sum(g) + x > budget:
            groups.append(g)
            g = []
        g.append(x)
    return groups + [g] if g else groups


def simulate(prompts, outs, B, min_admit):
    """Schedule only: per step the forwards' token counts and the running rows; per request the
    step it was admitted and the step it finished."""
    queue, running = list(range(len(prompts))), {}
    steps, admitted_at, finished_at = [], {}, {}
    step = 0
    while queue or running:
        free = B - len(running)
        forwards = []
        if queue and free and (not running or free >= min(min_admit, len(queue))):
            take, queue = queue[:free], queue[free:]
            forwards = [sum(g) for g in packed([prompts[i] for i in take])]
            for i in take:
                admitted_at[i] = step
                if outs[i] <= 1:
                    finished_at[i] = step
                else:
                    running[i] = outs[i] - 1   # decode steps left
        rows = len(running)
        for i in list(running):
            running[i] -= 1
            if running[i] == 0:
                del running[i]
                finished_at[i] = step
        steps.append((forwards, rows))
        step += 1
    return steps, admitted_at, finished_at


def fit_forward_cost(forwards):
    """(F, c1) minimizing squared error of max(F, c1 * tokens) over logged forwards."""
    best = None
    for F in (ms / 1e3 for ms in range(20, 81)):
        for c1 in (us / 1e6 for us in range(40, 141)):
            e = sum((max(F, c1 * t) - s) ** 2 for t, _, s in forwards)
            if best is None or e < best[0]:
                best = (e, F, c1)
    return best[1], best[2]


def clock(steps, F, c1, step_s, B, scale_rows):
    """Seconds at the end of each step."""
    t, out = 0.0, []
    for forwards, rows in steps:
        t += sum(max(F, c1 * x) for x in forwards)
        if rows:
            t += step_s * ((SWEEP_A + SWEEP_B * rows) / (SWEEP_A + SWEEP_B * B) if scale_rows else 1.0)
        out.append(t)
    return out


def p99(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.99 * len(xs)))]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("bench/results/bench_vllm_2*.json"))[-1]
    doc = json.load(open(path))
    print(path, "\n")
    rows = []
    for b in doc["benches"]:
        c = b["config"]
        if c["max_new_tokens"] == 1:
            continue
        B = c["max_batch_size"]
        runs = [r for r in b["runs"] if r["engine"] == VARIANT]
        rec = runs[0]["records"]
        prompts, outs = [r["prompt_tokens"] for r in rec], [r["tokens"] for r in rec]
        fw = [f for r in runs for f in r["phases"]["prefill_forwards"]]
        F, c1 = fit_forward_cost(fw)
        step_s = statistics.mean(r["phases"]["decode_retire_s"] / r["phases"]["steps"] for r in runs)
        span = statistics.mean(r["summary"]["span_s"] for r in runs)
        toks = statistics.mean(r["summary"]["output_tokens"] for r in runs)
        rec_steps = runs[0]["phases"]["steps"]
        print(f"B={B}: fitted prefill forward F = {1e3 * F:.0f} ms, c1 = {1e6 * c1:.0f} us/token; decode step "
              f"{1e3 * step_s:.1f} ms; recorded {rec_steps} steps, {runs[0]['phases']['admitting_steps']} admitting, "
              f"{len(runs[0]['phases']['prefill_forwards'])} forwards, {span:.1f} s")
        base = None
        for m in ((4, 8, 16) if B == 128 else (4, 8)):
            steps, adm, fin = simulate(prompts, outs, B, m)
            n_fw = sum(len(f) for f, _ in steps)
            pre = sum(max(F, c1 * x) for f, _ in steps for x in f)
            res = {}
            for scale in (False, True):
                t = clock(steps, F, c1, step_s, B, scale)
                end = t[-1]
                # first token at the end of the admitting step's prefill: approximate by the step's end
                ttft = [t[adm[i]] for i in adm]
                lat = [t[fin[i]] for i in fin]
                res[scale] = (end, toks / end, p99(ttft), p99(lat))
            if base is None:
                base = res
            rows.append((B, m, len(steps), sum(1 for f, _ in steps if f), n_fw, pre, res, base))
            print(f"  min_admit={m:2d}: {len(steps)} steps, {sum(1 for f, _ in steps if f)} admitting, {n_fw} forwards, "
                  f"prefill {pre:.1f} s, run {res[False][0]:.1f} s ({res[True][0]:.1f} s with row-scaled steps)")
    print("\n| B | min_admit | decode steps | prefill forwards | prefill s | run s | tok/s change vs 4 | P99 TTFT s | P99 latency s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for B, m, n_steps, n_adm, n_fw, pre, res, base in rows:
        rng = lambda k, f: " / ".join(f.format(res[s][k]) for s in (False, True))
        chg = " / ".join(f"{res[s][1] / base[s][1] - 1:+.1%}" for s in (False, True))
        print(f"| {B} | {m} | {n_steps} | {n_fw} | {pre:.1f} | {rng(0, '{:.1f}')} | {chg} | {rng(2, '{:.1f}')} | {rng(3, '{:.1f}')} |")
    print("\nEach pair: constant decode-step cost / step cost scaled by running rows.")


# ---- chunked prefill: python bench/min_admit_sim.py --chunked [bench/results/bench_mixed_step_<stamp>.json] ----
# Replays the same requests through a vLLM-V1-style schedule: a request takes a slot as soon as one is
# free; each step runs every decode row plus up to `budget` prompt tokens, FIFO over the admitted
# prompts, a prompt split across steps where the budget runs out (vLLM counts the decode rows in its
# budget; here the budget is prompt tokens on top of them). A prompt whose last chunk ran this step
# gets its first token from this step and decodes from the next.
# Step cost = today's decode step (row-scaled at the range's other end, as above) + the extra cost of
# C prompt tokens on a B-row step, curve(C) - curve(0), linear between measured C. Before the GPU run
# the curve is a prior, a flat marginal cost per prompt token (PRIOR_US); after it, the measured
# mixed-step JSON (no chunk attention / dense SDPA over the chunk: the attention bounds).
TODAY = ("bench/results/bench_host_ab_20261228T183259Z.json", "paged_kernel_graphs_packed_gqa_rule_lean")
BUDGETS = (256, 512)
# us per prompt token on a decode step. 40: the L4 at ~77 TFLOP/s on 3.1 GFLOP/token, a GEMM-only
# floor; 55: graphed owned prefill from 256 to 512 tokens (bench_prefill_microbench_20261227T052101Z);
# 70: vLLM shipped's prefill-only pass, 7.0-7.6 s for 110,213 tokens (bench_vllm_20261227T062955Z).
PRIOR_US = (40, 55, 70)


def simulate_chunked(prompts, outs, B, budget, min_admit=1, max_segments=None):
    """min_admit and max_segments (prompts per step, MAX_RIDERS in the engine) as in the engine
    (stage 3b); the defaults are the gate's original schedule."""
    queue, pref, running = list(range(len(prompts))), [], {}
    steps, first_at, finished_at = [], {}, {}
    step = 0
    while queue or pref or running:
        free = B - len(pref) - len(running)
        if queue and free and (not (pref or running) or free >= min(min_admit, len(queue))):
            take, queue = queue[:free], queue[free:]
            pref += [[i, prompts[i]] for i in take]
        rows, left, done, segs = len(running), budget, [], 0
        while pref and left and (max_segments is None or segs < max_segments):
            segs += 1
            take = min(left, pref[0][1])
            pref[0][1] -= take
            left -= take
            if pref[0][1] == 0:
                done.append(pref.pop(0)[0])
        for i in list(running):
            running[i] -= 1
            if running[i] == 0:
                del running[i]
                finished_at[i] = step
        for i in done:
            first_at[i] = step
            if outs[i] <= 1:
                finished_at[i] = step
            else:
                running[i] = outs[i] - 1
        steps.append((budget - left, rows))
        step += 1
    return steps, first_at, finished_at


# Whole prompts only (stage 3a, `--chunked --whole`): no prompt is split, so the chunk needs no paged
# attention, only a block-diagonal mask over itself. A prompt of at most `budget` tokens takes a slot
# at admission and waits in `pend`; each step runs the decode rows plus the FIFO prefix of `pend` that
# fits whole into the budget (at most MAX_RIDERS prompts), padded up to the next C bucket, one CUDA
# graph each. A longer prompt goes through today's packed prefill in the step it is admitted, before
# that step's decode. Admission follows min_admit as today (1 = whenever a slot frees).
C_BUCKETS = (32, 64, 128, 256)
MAX_RIDERS = 16


def simulate_whole(prompts, outs, B, budget, min_admit):
    queue, pend, running = list(range(len(prompts))), [], {}
    steps, first_at, finished_at = [], {}, {}
    step = 0

    def start(i):
        first_at[i] = step
        if outs[i] <= 1:
            finished_at[i] = step
        else:
            running[i] = outs[i] - 1

    while queue or pend or running:
        free = B - len(running) - len(pend)
        forwards = []
        if queue and free and (not (running or pend) or free >= min(min_admit, len(queue))):
            take, queue = queue[:free], queue[free:]
            long = [i for i in take if prompts[i] > budget]
            pend += [i for i in take if prompts[i] <= budget]
            forwards = [sum(g) for g in packed([prompts[i] for i in long])]
            for i in long:   # prefilled before this step's decode, which then includes them
                start(i)
        riders, c = [], 0
        while pend and len(riders) < MAX_RIDERS and c + prompts[pend[0]] <= budget:
            c += prompts[pend[0]]
            riders.append(pend.pop(0))
        rows = len(running)
        for i in list(running):
            running[i] -= 1
            if running[i] == 0:
                del running[i]
                finished_at[i] = step
        for i in riders:
            start(i)
        steps.append((next((x for x in C_BUCKETS if x >= c), c) if c else 0, rows, forwards))
        step += 1
    return steps, first_at, finished_at


def clock_whole(steps, extra, F, c1, step_s, B, scale_rows):
    t, out = 0.0, []
    for c, rows, forwards in steps:
        t += sum(max(F, c1 * x) for x in forwards)
        dec = step_s * ((SWEEP_A + SWEEP_B * rows) / (SWEEP_A + SWEEP_B * B) if scale_rows else 1.0)
        t += (dec if rows or c else 0.0) + (interp(extra, c) if c else 0.0)
        out.append(t)
    return out


def interp(curve, c):
    xs = sorted(curve)
    if c >= xs[-1]:
        lo, hi = xs[-2], xs[-1]
    else:
        hi = next(x for x in xs if x >= c)
        lo = xs[max(0, xs.index(hi) - 1)]
    if hi == lo:
        return curve[lo]
    return curve[lo] + (curve[hi] - curve[lo]) * (c - lo) / (hi - lo)


def clock_chunked(steps, extra, step_s, B, scale_rows, buckets=None):
    """buckets: charge each step's prompt tokens at the next bucket up, as its padded graph runs."""
    t, out = 0.0, []
    for c, rows in steps:
        if buckets and c:
            c = next(b for b in buckets if b >= c)
        dec = step_s * ((SWEEP_A + SWEEP_B * rows) / (SWEEP_A + SWEEP_B * B) if scale_rows else 1.0)
        t += dec + interp(extra, c)
        out.append(t)
    return out


def measured_curves(path):
    """B -> {bound: {C: extra seconds over C = 0}} from a mixed_step JSON."""
    doc = json.load(open(path))["mixed_step"]["mixed_step_cost"]
    out = {}
    for key, v in doc.items():
        by = v["by_chunk_tokens"]
        base = by["0"]["no_chunk_attention"]["median_ms"]
        out[v["rows"]] = {b: {int(c): (r.get(b, r["no_chunk_attention"])["median_ms"] - base) / 1e3
                              for c, r in by.items()} for b in ("no_chunk_attention", "dense_sdpa")}
    return out


def summarize(t, first_at, finished_at, outs, toks):
    tpot = [(t[finished_at[i]] - t[first_at[i]]) / (outs[i] - 1) for i in finished_at if outs[i] > 1]
    return t[-1], toks / t[-1], p99([t[first_at[i]] for i in first_at]), p99(tpot), statistics.median(tpot)


def chunked_main(curve_path, whole=False):
    doc = json.load(open(TODAY[0]))
    measured = measured_curves(curve_path) if curve_path else None
    print(TODAY[0], TODAY[1], "| curve:", curve_path or f"prior, {PRIOR_US} us per prompt token", "\n")
    print("| B | schedule | steps | run s | tok/s | change vs unchunked | P99 TTFT s | TPOT p50 ms | TPOT p99 ms |")
    print("|---|---|---|---|---|---|---|---|---|")
    for b in doc["benches"]:
        c = b["config"]
        B = c["max_batch_size"]
        runs = [r for r in b["runs"] if r["engine"] == TODAY[1]]
        rec = runs[0]["records"]
        prompts, outs = [r["prompt_tokens"] for r in rec], [r["tokens"] for r in rec]
        toks = statistics.mean(r["summary"]["output_tokens"] for r in runs)
        F, c1 = fit_forward_cost([f for r in runs for f in r["phases"]["prefill_forwards"]])
        step_s = statistics.mean(r["phases"]["decode_retire_s"] / r["phases"]["steps"] for r in runs)
        s = runs[0]["summary"]
        print(f"| {B} | measured today (rep 0) | {runs[0]['phases']['steps']} | {s['span_s']:.1f} | "
              f"{statistics.mean(r['summary']['throughput_tok_s'] for r in runs):,.0f} | | {s['ttft_s']['p99']:.1f} | "
              f"{1e3 * s['tpot_s']['p50']:.1f} | {1e3 * s['tpot_s']['p99']:.1f} |")
        steps, adm, fin = simulate(prompts, outs, B, max(4, B // 16))
        base = {sc: summarize(clock(steps, F, c1, step_s, B, sc), adm, fin, outs, toks) for sc in (False, True)}
        fmt = lambda res, k, f: " / ".join(f.format(res[x][k] * (1e3 if k > 2 else 1)) for x in sorted(res))
        print(f"| {B} | simulated unchunked | {len(steps)} | {fmt(base, 0, '{:.1f}')} | {fmt(base, 1, '{:,.0f}')} | | "
              f"{fmt(base, 2, '{:.1f}')} | {fmt(base, 4, '{:.1f}')} | {fmt(base, 3, '{:.1f}')} |")
        curves = ({f"{u} us/token": {0: 0.0, 1: u * 1e-6} for u in PRIOR_US} if measured is None else
                  {k: v for k, v in measured[B].items()})
        for budget in BUDGETS:
            steps, first_at, fin = simulate_chunked(prompts, outs, B, budget)
            for name, extra in curves.items():
                if measured is None:
                    extra = {0: 0.0, budget: extra[1] * budget}
                res = {sc: summarize(clock_chunked(steps, extra, step_s, B, sc), first_at, fin, outs, toks)
                       for sc in (False, True)}
                chg = " / ".join(f"{res[x][1] / base[x][1] - 1:+.1%}" for x in sorted(res))
                print(f"| {B} | chunked {budget}, {name} | {len(steps)} | {fmt(res, 0, '{:.1f}')} | "
                      f"{fmt(res, 1, '{:,.0f}')} | {chg} | {fmt(res, 2, '{:.1f}')} | {fmt(res, 4, '{:.1f}')} | "
                      f"{fmt(res, 3, '{:.1f}')} |")
        if measured is not None and whole:
            ext = measured[B]["dense_sdpa"]
            for m in (1, max(4, B // 16)):
                steps, first_at, fin = simulate_whole(prompts, outs, B, 256, m)
                res = {sc: summarize(clock_whole(steps, ext, F, c1, step_s, B, sc), first_at, fin, outs, toks)
                       for sc in (False, True)}
                chg = " / ".join(f"{res[x][1] / base[x][1] - 1:+.1%}" for x in sorted(res))
                n_fw = sum(len(f) for _, _, f in steps)
                riding = sum(1 for c, _, _ in steps if c)
                print(f"| {B} | whole prompts <= 256, min_admit={m}, dense_sdpa ({riding} mixed steps, {n_fw} "
                      f"packed forwards) | {len(steps)} | {fmt(res, 0, '{:.1f}')} | {fmt(res, 1, '{:,.0f}')} | {chg} | "
                      f"{fmt(res, 2, '{:.1f}')} | {fmt(res, 4, '{:.1f}')} | {fmt(res, 3, '{:.1f}')} |")
    print("\nEach pair: constant decode-step cost / step cost scaled by running rows. Simulated TPOT is per "
          "request, (finish - first) / (tokens - 1), as the harness computes it.")


def split_main(curve_path):
    """Stage 3b: prompts split across steps (K6), budget 256, every chunk padded to its C bucket,
    at most MAX_RIDERS prompts per step, min_admit = 1 and the rule, against the replayed unchunked
    default and against whole prompts only (3a)."""
    doc = json.load(open(TODAY[0]))
    measured = measured_curves(curve_path)
    print(TODAY[0], TODAY[1], "| curve:", curve_path, "\n")
    print("| B | schedule | steps | run s | tok/s change vs unchunked | P99 TTFT s | TPOT p50 ms | TPOT p99 ms |")
    print("|---|---|---|---|---|---|---|---|")
    for b in doc["benches"]:
        B = b["config"]["max_batch_size"]
        runs = [r for r in b["runs"] if r["engine"] == TODAY[1]]
        rec = runs[0]["records"]
        prompts, outs = [r["prompt_tokens"] for r in rec], [r["tokens"] for r in rec]
        toks = statistics.mean(r["summary"]["output_tokens"] for r in runs)
        F, c1 = fit_forward_cost([f for r in runs for f in r["phases"]["prefill_forwards"]])
        step_s = statistics.mean(r["phases"]["decode_retire_s"] / r["phases"]["steps"] for r in runs)
        steps, adm, fin = simulate(prompts, outs, B, max(4, B // 16))
        base = {sc: summarize(clock(steps, F, c1, step_s, B, sc), adm, fin, outs, toks) for sc in (False, True)}
        ext = measured[B]["dense_sdpa"]
        rows = []
        for m in (1, max(4, B // 16)):
            st, fa, fi = simulate_whole(prompts, outs, B, 256, m)
            rows.append((f"whole prompts (3a), min_admit={m}", len(st),
                         {sc: summarize(clock_whole(st, ext, F, c1, step_s, B, sc), fa, fi, outs, toks) for sc in (False, True)}))
            st, fa, fi = simulate_chunked(prompts, outs, B, 256, m, MAX_RIDERS)
            rows.append((f"split (3b), min_admit={m}", len(st),
                         {sc: summarize(clock_chunked(st, ext, step_s, B, sc, C_BUCKETS), fa, fi, outs, toks) for sc in (False, True)}))
        for name, n, res in rows:
            f = lambda k, fm: " / ".join(fm.format(res[x][k] * (1e3 if k > 2 else 1)) for x in sorted(res))
            chg = " / ".join(f"{res[x][1] / base[x][1] - 1:+.1%}" for x in sorted(res))
            print(f"| {B} | {name} | {n} | {f(0, '{:.1f}')} | {chg} | {f(2, '{:.1f}')} | {f(4, '{:.1f}')} | {f(3, '{:.1f}')} |")
    print("\nEach pair: constant decode-step cost / step cost scaled by running rows.")


SMOKE_VARIANTS = {"paged_kernel_graphs_packed_gqa_rule_mixed": None, "paged_kernel_graphs_packed_gqa_mixed_m1": 1}


def smoke_main(smoke_path, curve_path):
    """Stage 3b's smoke gate: each split variant's measured tok/s change on the smoke's own requests
    against the replay of exactly those requests; pass if measured >= replayed - 2 points."""
    today = json.load(open(TODAY[0]))
    ext = measured_curves(curve_path)
    doc = json.load(open(smoke_path))
    ok = True
    print(smoke_path, "| curve:", curve_path, "\n")
    print("| B | variant | replayed (constant / row-scaled) | measured | gate |")
    print("|---|---|---|---|---|")
    for b in doc["benches"]:
        if b["config"]["rates_req_s"] != [None]:
            continue
        B = b["config"]["max_batch_size"]
        ref = [r for bb in today["benches"] if bb["config"]["max_batch_size"] == B for r in bb["runs"] if r["engine"] == TODAY[1]]
        F, c1 = fit_forward_cost([f for r in ref for f in r["phases"]["prefill_forwards"]])
        step_s = statistics.mean(r["phases"]["decode_retire_s"] / r["phases"]["steps"] for r in ref)
        runs = {r["engine"]: r for r in b["runs"]}
        base_run = runs["paged_kernel_graphs_packed_gqa_rule"]
        rec = base_run["records"]
        prompts, outs = [r["prompt_tokens"] for r in rec], [r["tokens"] for r in rec]
        toks = sum(outs)
        st, adm, fin = simulate(prompts, outs, B, max(4, B // 16))
        base = {sc: summarize(clock(st, F, c1, step_s, B, sc), adm, fin, outs, toks) for sc in (False, True)}
        for e, m in SMOKE_VARIANTS.items():
            m = max(4, B // 16) if m is None else m
            st, fa, fi = simulate_chunked(prompts, outs, B, 256, m, MAX_RIDERS)
            res = {sc: summarize(clock_chunked(st, ext[B]["dense_sdpa"], step_s, B, sc, C_BUCKETS), fa, fi, outs, toks)
                   for sc in (False, True)}
            replayed = [res[sc][1] / base[sc][1] - 1 for sc in (False, True)]
            measured = runs[e]["summary"]["throughput_tok_s"] / base_run["summary"]["throughput_tok_s"] - 1
            passed = measured >= min(replayed) - 0.02
            ok &= passed
            print(f"| {B} | {e} (min_admit={m}) | {replayed[0]:+.1%} / {replayed[1]:+.1%} | {measured:+.1%} | "
                  f"{'pass' if passed else 'FAIL'} |")
    print("\nsmoke gate:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        sys.exit(0 if smoke_main(*[a for a in sys.argv[1:] if a != "--smoke"]) else 1)
    elif "--split" in sys.argv:
        split_main([a for a in sys.argv[1:] if a != "--split"][0])
    elif "--chunked" in sys.argv:
        rest = [a for a in sys.argv[1:] if a not in ("--chunked", "--whole")]
        chunked_main(rest[0] if rest else None, whole="--whole" in sys.argv)
    else:
        main()
