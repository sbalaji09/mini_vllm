"""Stage 1 of the prefill-padding work: replay the kernel engine's recorded admissions and
compare ways of grouping each step's admitted prompts into prefill forwards. CPU only.

    python bench/prefill_policy.py [bench/results/bench_vllm_<stamp>.json]

Cost model, per prefill forward: max(F, c1 * tokens + ca * attention entries).
- F is the host floor of one eager forward. The host queues kernels ahead of the GPU, so host
  and GPU time overlap and the larger one is the cost. The Dec 18 profile measured a lone
  prompt's admit at 58-60 ms for 46 and for 583 tokens (host time, not GPU time), on an older
  engine and host. F and c1 are fitted jointly (grid over F, least squares in c1) to every
  engine run in the file: admit_s against the replay of today's grouping. Each table row also
  gives the prediction at F = 0 and at the profile's F, which bracket it.
- tokens: rows x longest prompt when left-padded, the real total when packed.
- attention entries: dense score-matrix entries, rows x longest^2 padded, (sum of lengths)^2
  packed with a block-diagonal mask (SDPA with a mask computes every entry).
- ca = c1 x attention FLOPs per entry / linear FLOPs per token (inferred, not measured).
The replay holds each step's admitted set fixed; a faster prefill would shift later
admissions, which it ignores.
"""
import glob
import json
import sys

BUDGET = 8192   # prefill_batch_tokens
PADDED = "paged_kernel_graphs_bp_min4"   # the left-padded engine the replay models; files may hold other variants


def admissions(records):
    """Prompt lengths admitted per engine step, in step order (records sharing a first-token stamp)."""
    steps = {}
    for r in records:
        steps.setdefault(r["first"], []).append(r["prompt_tokens"])
    return [sorted(v) for _, v in sorted(steps.items())]


def sort_and_chunk(lens, budget=BUDGET):
    """PagedKernelEngine._admit today: sorted, cut when the padded group would pass the budget."""
    groups, g = [], []
    for x in sorted(lens):
        if g and (len(g) + 1) * x > budget:
            groups.append(g)
            g = []
        g.append(x)
    return groups + [g]


def ratio_split(lens, ratio, budget=BUDGET):
    """sort_and_chunk, also cutting when the longest/shortest prompt ratio would pass `ratio`."""
    groups, g = [], []
    for x in sorted(lens):
        if g and ((len(g) + 1) * x > budget or x > ratio * g[0]):
            groups.append(g)
            g = []
        g.append(x)
    return groups + [g]


def optimal(lens, cost, budget=BUDGET):
    """Partition of the sorted lengths into contiguous groups minimizing sum(cost(group)), each
    group within the padded budget. Contiguous groups of the sorted list are enough: swapping
    two prompts across groups so the shorter sits with the shorter group never raises either max."""
    x = sorted(lens)
    n = len(x)
    best, cut = [0.0] + [float("inf")] * n, [0] * (n + 1)
    for j in range(1, n + 1):
        for i in range(j - 1, -1, -1):
            if (j - i) * x[j - 1] > budget:
                break
            c = best[i] + cost(x[i:j])
            if c < best[j]:
                best[j], cut[j] = c, i
    groups, j = [], n
    while j:
        groups.append(x[cut[j]:j])
        j = cut[j]
    return groups[::-1]


def packed(lens, budget):
    """No padding: concatenate prompts into forwards of at most `budget` real tokens."""
    groups, g = [], []
    for x in sorted(lens):
        if g and sum(g) + x > budget:
            groups.append(g)
            g = []
        g.append(x)
    return groups + [g]


def padded_tokens(groups):
    return sum(len(g) * max(g) for g in groups)


def attn_tokens2(groups, packed_rows):
    """Score-matrix entries: dense causal attention over each forward's sequence length. Padded:
    rows x longest^2. Packed with a dense block-diagonal mask: (sum of lengths)^2."""
    if packed_rows:
        return sum(sum(g) ** 2 for g in groups)
    return sum(len(g) * max(g) ** 2 for g in groups)


# Qwen2.5-1.5B: 28 layers, 12 query heads of 128; QK^T and PV are 2 FLOPs each per entry per
# head-dim; the linear layers are 2 FLOPs per parameter per token.
ATTN_FLOPS_PER_ENTRY = 28 * 12 * 128 * 4
LINEAR_FLOPS_PER_TOKEN = 2 * 1.54e9


def forward_costs(groups, is_packed, F, c1):
    ca = c1 * ATTN_FLOPS_PER_ENTRY / LINEAR_FLOPS_PER_TOKEN
    for g in groups:
        tok = sum(g) if is_packed else len(g) * max(g)
        ent = sum(g) ** 2 if is_packed else len(g) * max(g) ** 2
        yield max(F, c1 * tok + ca * ent)


def _errors(runs, F, c1):
    return [sum(forward_costs([g for s in steps for g in sort_and_chunk(s)], False, F, c1)) - t
            for steps, t in runs]


def fit_c1(runs, F):
    """c1 zeroing the summed error of the replayed admit_s under today's grouping (bisection:
    the prediction is monotone in c1)."""
    lo, hi = 1e-6, 1e-3
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(_errors(runs, F, mid)) < 0 else (lo, mid)
    return lo


def fit(runs):
    """(F, c1, worst relative error): F on a 1 ms grid up to 80 ms, c1 per F, least squared error."""
    best = None
    for F in (ms / 1e3 for ms in range(81)):
        c1 = fit_c1(runs, F)
        e = _errors(runs, F, c1)
        if best is None or sum(x * x for x in e) < best[0]:
            best = (sum(x * x for x in e), F, c1, max(abs(x) / t for x, (_, t) in zip(e, runs)))
    return best[1:]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("bench/results/bench_vllm_2*.json"))[-1]
    prof_path = sorted(glob.glob("bench/results/bench_profile_2*.json"))[-1]
    prof = json.load(open(prof_path))["profile"]["prefill"]
    F_prof = min(p["unprofiled_admit"]["median_ms"] for p in prof.values()) / 1e3
    doc = json.load(open(path))
    runs = []   # (label, steps, admit_s, real tokens)
    for b in doc["benches"]:
        c = b["config"]
        kind = "run" if c["max_new_tokens"] > 1 else "prefill-only"
        for r in b["runs"]:
            if r["engine"] == PADDED:
                runs.append((f"B={c['max_batch_size']} {kind} rep {r['rep']}", admissions(r["records"]),
                             r["phases"]["admit_s"], sum(x["prompt_tokens"] for x in r["records"])))
    pairs = [(s, t) for _, s, t, _ in runs]
    # (B, rep) -> (span_s, output tokens) for the engine's full runs; vLLM shipped's mean tok/s per B
    full, vllm = {}, {}
    for b in doc["benches"]:
        c = b["config"]
        if c["max_new_tokens"] > 1:
            for r in b["runs"]:
                if r["engine"] == PADDED:
                    full[(c["max_batch_size"], r["rep"])] = (r["summary"]["span_s"], r["summary"]["output_tokens"])
                elif r["engine"] == "vllm_shipped":
                    vllm.setdefault(c["max_batch_size"], []).append(r["summary"]["throughput_tok_s"])
    F, c1, err = fit(pairs)
    alt = [(F0, fit_c1(pairs, F0)) for F0 in (0.0, F_prof)]
    cost = lambda g: next(forward_costs([g], False, F, c1))
    print(f"{path}\nfit over {len(runs)} engine runs: F = {1e3 * F:.0f} ms per forward, c1 = {1e6 * c1:.1f} us "
          f"per token, worst relative error {100 * err:.1f}%. Bracket: F = 0 (c1 = {1e6 * alt[0][1]:.1f}) and "
          f"the profile's F = {1e3 * F_prof:.0f} ms (c1 = {1e6 * alt[1][1]:.1f}, {prof_path}).\n")

    policies = [("sort-and-chunk (today)", sort_and_chunk, False)]
    policies += [(f"ratio split <= {r}x", lambda s, r=r: ratio_split(s, r), False) for r in (1.5, 2, 3)]
    policies += [("optimal partition", lambda s: optimal(s, cost), False)]
    policies += [(f"packed, <= {b} real tokens", lambda s, b=b: packed(s, b), True) for b in (8192, 2048)]
    print("| run | policy | forwards | prefill tokens | x real | attention entries (M) | predicted prefill s "
          "| at F = 0 / profile F | recorded s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, steps, admit_s, real in runs:
        if not label.endswith("rep 0"):
            continue
        for name, policy, is_packed in policies:
            gs = [g for s in steps for g in policy(s)]
            toks = sum(map(sum, gs)) if is_packed else padded_tokens(gs)
            print(f"| {label[:-6]} | {name} | {len(gs)} | {toks:,} | {toks / real:.2f} | "
                  f"{attn_tokens2(gs, is_packed) / 1e6:,.0f} | {sum(forward_costs(gs, is_packed, F, c1)):.1f} | "
                  + " / ".join(f"{sum(forward_costs(gs, is_packed, *a)):.1f}" for a in alt) + f" | {admit_s:.1f} |")

    predict(runs, full, vllm, [(F, c1), *alt])


def predict(runs, full, vllm, models, cap=2048):
    """Pre-registered effect of packed prefill (forwards of at most `cap` real tokens) on the
    full runs: prefill saved = recorded admit_s - predicted packed prefill, decode unchanged."""
    print(f"\nPrediction, packed prefill (<= {cap} real tokens per forward), mean of reps; "
          "range = F = 0 / profile F:\n")
    print("| B | recorded prefill s | predicted prefill s | prefill saved s | run s | tok/s | change | vs vLLM shipped |")
    print("|---|---|---|---|---|---|---|---|")
    for B in sorted({b for b, _ in full}):
        reps = [(steps, admit_s, *full[(B, int(label.rsplit(" ", 1)[1]))]) for label, steps, admit_s, _ in runs
                if label.startswith(f"B={B} run ")]
        span = sum(r[2] for r in reps) / len(reps)
        toks = sum(r[3] for r in reps) / len(reps)
        admit = sum(r[1] for r in reps) / len(reps)
        v = sum(vllm[B]) / len(vllm[B])
        per = []
        for F, c1 in models:
            pre = sum(sum(forward_costs([g for s in r[0] for g in packed(s, cap)], True, F, c1)) for r in reps) / len(reps)
            tps = toks / (span - (admit - pre))
            per.append((pre, admit - pre, tps, tps * len(reps) / sum(r[3] / r[2] for r in reps) - 1, tps / v))
        fmt = lambda i, f: f.format(per[0][i]) + " (" + " / ".join(f.format(x[i]) for x in per[1:]) + ")"
        print(f"| {B} | {admit:.1f} | {fmt(0, '{:.1f}')} | {fmt(1, '{:.1f}')} | {span:.1f} | {fmt(2, '{:,.0f}')} | "
              f"{fmt(3, '{:+.0%}')} | {fmt(4, '{:.0%}')} |")


if __name__ == "__main__":
    main()
