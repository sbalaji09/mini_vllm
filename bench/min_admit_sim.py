"""Predict what min_admit does to the kernel engine's closed-loop run, on CPU, before measuring it.

    python bench/min_admit_sim.py [bench/results/bench_vllm_<stamp>.json]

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


if __name__ == "__main__":
    main()
