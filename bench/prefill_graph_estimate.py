"""What CUDA graphs for prefill would buy end to end, from committed measurements. CPU only.

    python bench/prefill_graph_estimate.py MICROBENCH RUN [RUN ...]

MICROBENCH is a bench_prefill_microbench_*.json (one prefill forward timed three ways per packed
size: HF forward + write_prompts, the owned forward eager, the owned forward replayed from a CUDA
graph padded to its bucket; produced on the prefill-graphs branch, which is not merged). Each RUN
is a result file whose kernel-engine runs logged every prefill forward. For every logged forward,
the estimate scales its measured time by best / HF at its real token count, where best is the
faster of the owned forward eager and the graph replay at the next bucket (linear interpolation
between the microbenchmark's sizes). Decode is held fixed.
"""
import bisect
import json
import statistics
import sys


def load_curves(path):
    mb = json.load(open(path))["prefill_microbench"]
    pts = sorted((r["real_tokens"], r["hf"]["median_ms"], r["owned_eager"]["median_ms"]) for r in mb["prefill_microbench"].values())
    graph = {}   # bucket -> replay ms, the median over the sizes that use it
    for r in mb["prefill_microbench"].values():
        graph.setdefault(r["bucket"], []).append(r["owned_graph"]["median_ms"])
    return pts, {b: statistics.median(v) for b, v in graph.items()}


def interp(pts, T, col):
    xs = [p[0] for p in pts]
    i = bisect.bisect_left(xs, T)
    if i == 0:
        return pts[0][col]
    if i == len(pts):
        return pts[-1][col] * T / pts[-1][0]
    (x0, *a), (x1, *b) = pts[i - 1], pts[i]
    return a[col - 1] + (b[col - 1] - a[col - 1]) * (T - x0) / (x1 - x0)


def ratio(pts, graph, T):
    bucket = next((b for b in sorted(graph) if b >= T), None)
    best = min(interp(pts, T, 2), graph[bucket] if bucket else float("inf"))
    return best / interp(pts, T, 1)


def main():
    pts, graph = load_curves(sys.argv[1])
    print("| run | B | engine | prefill forwards | prefill saved (s) | run (s) | tok/s change |")
    print("|---|---|---|---|---|---|---|")
    for path in sys.argv[2:]:
        doc = json.load(open(path))
        for b in doc["benches"]:
            if b["config"]["max_new_tokens"] == 1:
                continue
            for e in b["config"]["engines"]:
                rs = [r for r in b["runs"] if r["engine"] == e and "prefill_forwards" in r.get("phases", {})]
                if not rs:
                    continue
                saved = statistics.mean(sum(f[2] * (1 - ratio(pts, graph, f[1])) for f in r["phases"]["prefill_forwards"])
                                        for r in rs)
                span = statistics.mean(r["summary"]["span_s"] for r in rs)
                print(f"| {path.rsplit('/', 1)[-1]} | {b['config']['max_batch_size']} | {e} | "
                      f"{len(rs[0]['phases']['prefill_forwards'])} | {saved:.2f} | {span:.1f} | {span / (span - saved) - 1:+.1%} |")


if __name__ == "__main__":
    main()
