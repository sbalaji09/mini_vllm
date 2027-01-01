"""
Run the benchmark on a Modal L4 and write bench/results/<job>_<timestamp>.json locally.

    modal run bench/modal_run.py --job smoke     # small; estimates per-engine cost
    modal run bench/modal_run.py --job legacy    # the README's old config: n=100, B=16, cap=128
    modal run bench/modal_run.py --job closed    # N=1000 real prompts, all at t=0
    modal run bench/modal_run.py --job open      # N per rate, Poisson arrivals, rate sweep
    modal run bench/modal_run.py --job profile   # torch.profiler breakdown of paged_kernel
    modal run bench/modal_run.py --job profile_graph   # GPU time by kernel category, graphed decode step, B=128 and 32
    modal run bench/modal_run.py --job profile_default   # default engine: closed-loop split, decode step's GEMMs one by one
    modal run bench/modal_run.py --job decode_host   # the graphed decode step's host side, piece by piece
    modal run bench/modal_run.py --job mixed_step    # decode step + C prompt tokens: the chunked-prefill gate
    modal run bench/modal_run.py --job tests     # pytest -m gpu (kernels, kernel engine)
    modal run bench/modal_run.py --job microbench  # Triton kernel vs gather+attend vs SDPA
    modal run bench/modal_run.py --job sampler_microbench  # greedy sampler: K4 kernel vs the torch path
    modal run bench/modal_run.py --job vllm      # kernel engine vs real vLLM, same workload, B=32 and 128
    modal run bench/modal_run.py --job mismatch  # engine vs teacher-forced HF logprobs (GRPO ratio bias)

Non-smoke jobs refuse to run from a dirty tree, so every committed JSON maps to one commit.
"""
import os, sys, time

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))

app = modal.App("mini-vllm-bench")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_pyproject(os.path.join(ROOT, "pyproject.toml"), optional_dependencies=["test"])
    .add_local_dir(ROOT, "/root/mini_vllm",
                   ignore=[".venv", ".git", "**/__pycache__", "bench/results", ".pytest_cache"])
)
# vLLM is a baseline only: its own image, because it pins its own torch (2.14 for 0.35.0),
# and nothing from it reaches the engine's image or pyproject.toml.
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.35.0")
    .add_local_dir(os.path.join(ROOT, "bench"), "/root/mini_vllm/bench",
                   ignore=["**/__pycache__", "results", "prompts"])
    .add_local_file(os.path.join(ROOT, "kv_cache.py"), "/root/mini_vllm/kv_cache.py")   # BLOCK_SIZE, for the matched pool size
)
hf_cache = modal.Volume.from_name("mini-vllm-hf-cache", create_if_missing=True)
# GRPO checkpoints: a container Modal restarts mid-run resumes from its last step
ckpt = modal.Volume.from_name("mini-vllm-grpo-ckpt", create_if_missing=True)

# paged_kernel_graphs_bp_min8 lost to min4 in bench_smoke_prefill_20261218T070826Z.json
# (fewer, bigger prefills, but more decode steps with idle slots), so full runs use min4.
ALL = ("static", "continuous", "paged_gather", "paged_kernel", "paged_kernel_graphs",
       "paged_kernel_graphs_bp", "paged_kernel_graphs_bp_min4")
PREFILL_VARIANTS = ("paged_kernel_graphs", "paged_kernel_graphs_bp",
                    "paged_kernel_graphs_bp_min4", "paged_kernel_graphs_bp_min8")
# Sizes come from the smoke run's measured speeds, to stay inside a ~2 GPU-hour budget.
# paged_gather is left out of the N=1000 run: at ~85 tok/s one rep alone costs ~16 GPU-min,
# and its README claim was made on the legacy config, which runs it 3 times.
# the default, and prompts split across decode steps through K6 (stage 3b, the min_admit rule)
VLLM_ROUND_ENGINES = ("paged_kernel_graphs_packed_gqa_rule", "paged_kernel_graphs_packed_gqa_rule_mixed")
MIXED_ROUND_ENGINES = ("paged_kernel_graphs_packed_gqa_rule", "paged_kernel_graphs_packed_gqa_rule_mixed",
                       "paged_kernel_graphs_packed_gqa_mixed_m1")
BUDGET_SWEEP = ("paged_kernel_graphs_packed_gqa_mixed_m1_b128", "paged_kernel_graphs_packed_gqa_mixed_m1_b512")
JOBS = {
    "legacy": [dict(workload="legacy", n=100, B=16, cap=128, engines=ALL, reps=3)],
    "closed": [dict(workload="dolly15k", n=1000, B=32, cap=128,
                    engines=("static", "continuous", "paged_kernel_graphs", "paged_kernel_graphs_bp",
                             "paged_kernel_graphs_bp_min4"), reps=3)],
    # Does waiting for free slots (min_admit) cost TTFT under load? Rates straddle the graph
    # engine's closed-loop capacity (about 10 req/s).
    "open_kernel": [dict(workload="dolly15k", n=200, B=32, cap=128,
                         engines=("paged_kernel_graphs", "paged_kernel_graphs_bp_min4"),
                         reps=3, rates=(3.0, 6.0, 9.0, 12.0))],
    # Rates straddle capacity (closed loop, B=32, bench_closed_20261218T013937Z.json): static
    # 3.53 req/s, continuous 4.52 req/s.
    # N=200 per rate x 3 reps keeps the sweep near 34 GPU-min; above capacity the queue grows
    # for the whole run, so P99 there depends on N and is reported as overload, not a steady state.
    "open": [dict(workload="dolly15k", n=200, B=32, cap=128, engines=("static", "continuous"),
                  reps=3, rates=(1.5, 3.0, 4.5, 6.0))],
    # Decode at B=32 is near GPU-bound, so B is the next lever. static is left out above
    # B=32: its prefill builds full [B, L, vocab] logits, about 19 GB at B=64 on dolly15k.
    "batch_sweep": [dict(workload="dolly15k", n=1000, B=b, cap=128,
                         engines=("continuous", "paged_kernel_graphs_bp_min4"), reps=3)
                    for b in (32, 64, 128)],
    "smoke_batch": [dict(workload="dolly15k", n=200, B=128, cap=128,
                         engines=("continuous", "paged_kernel_graphs_bp_min4"), reps=1)],
    # GRPO-shaped rollout: 64 GSM8K prompts x 8 samples at B=128. Same engine either way;
    # _shared submits each prompt's 8 samples as one group (one prefill, shared prompt blocks).
    # Decoding is greedy, so a group's samples are identical: the decode work matches between
    # the two engines, and only prefill and KV memory differ.
    "rl_sharing": [dict(workload="gsm8k_test", n=64, group_size=8, B=128, cap=256,
                        engines=("paged_kernel_graphs_bp_min4", "paged_kernel_graphs_bp_min4_shared"),
                        reps=3)],
    # The engine as the GRPO loop uses it (groups sampled at T=1), against greedy groups, same
    # workload as rl_sharing. Sampled answers run to different lengths; tok/s is per token.
    "rl_rollout": [dict(workload="gsm8k_test", n=64, group_size=8, B=128, cap=256,
                        engines=("paged_kernel_graphs_bp_min4_shared", "paged_kernel_graphs_bp_min4_shared_t1"),
                        reps=3)],
    "smoke_rl_rollout": [dict(workload="gsm8k_test", n=16, group_size=8, B=64, cap=64,
                              engines=("paged_kernel_graphs_bp_min4_shared", "paged_kernel_graphs_bp_min4_shared_t1"),
                              reps=1)],
    # Why the first answer token's logprob mismatch is ~4x a decode token's (bench/first_token.py)
    "first_token": [dict(n_prompts=128, pad=64, rollout_prompts=64, group=8, cap=256)],
    "smoke_first_token": [dict(n_prompts=8, pad=16, rollout_prompts=4, group=4, cap=32)],
    "smoke_sharing": [dict(workload="gsm8k_test", n=16, group_size=8, B=64, cap=64,
                           engines=("paged_kernel_graphs_bp_min4", "paged_kernel_graphs_bp_min4_shared"),
                           reps=1)],
    # Engine-vs-trainer logprob mismatch on a GRPO-shaped rollout (sampled at T=1).
    "mismatch": [dict(n_prompts=64, group_size=8, B=128, cap=256)],
    "smoke_mismatch": [dict(n_prompts=8, group_size=4, B=128, cap=64)],
    # GRPO on GSM8K (bench/grpo_run.py). Sized from smoke_grpo's measured step time.
    "grpo": [dict(steps=60, n_prompts=32, group=8, cap=512, eval_every=10)],
    "smoke_grpo": [dict(steps=2, n_prompts=32, group=8, cap=512, eval_every=2, eval_n=64)],
    # Kernel engine vs vLLM (bench/vllm_baseline.py) on the closed-loop Dolly workload at the
    # README's two headline batch sizes. The cap=1 specs are prefill-only passes: both sides
    # prefill all 1000 prompts and emit one token, which times prefill alone.
    # The default engine (fused q/k/v and gate/up measured no gain: bench_vllm_20261227T062955Z.json).
    "vllm": [dict(workload="dolly15k", n=1000, B=b, cap=cap, engines=VLLM_ROUND_ENGINES, reps=reps)
             for b in (32, 128) for cap, reps in ((128, 3), (1, 1))],
    "smoke_vllm": [dict(workload="dolly15k", n=128, B=b, cap=cap, engines=VLLM_ROUND_ENGINES, reps=1)
                   for b in (32, 128) for cap in (128, 1)],
    # Continuous vs static batching on the same engine (paged_kernel_static: admit only into an
    # empty engine), for the fixed-P99 headline.
    # Rates straddle both capacities (smoke_p99, closed loop: static about 8.8 req/s, continuous
    # about 11); N=300 per rate x 3 reps keeps the sweep near 53 GPU-min.
    "p99": [dict(workload="dolly15k", n=300, B=32, cap=128,
                 engines=("paged_kernel_static", "paged_kernel_graphs_bp_min4"), reps=3,
                 rates=(3.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0))],
    "smoke_p99": [dict(workload="dolly15k", n=200, B=32, cap=128,
                       engines=("paged_kernel_static", "paged_kernel_graphs_bp_min4"), reps=1),
                  dict(workload="dolly15k", n=100, B=32, cap=128,
                       engines=("paged_kernel_static", "paged_kernel_graphs_bp_min4"), reps=1, rates=(6.0,))],
    # Stage 3a (bench/chunked_prefill_prediction.md): whole prompts of <= 256 tokens ride on decode
    # steps. Closed loop against the default in the same round; open loop with the variant the replay
    # predicts best at each B (min_admit=1 at B=32, the rule at B=128). Rates straddle the default's
    # closed-loop capacity: about 15.7 req/s at B=32, 37.6 at B=128 (bench_host_ab_20261228T183259Z.json).
    "mixed": [dict(workload="dolly15k", n=1000, B=b, cap=128, reps=3, engines=MIXED_ROUND_ENGINES)
              for b in (32, 128)]
             + [dict(workload="dolly15k", n=300, B=32, cap=128, reps=3, rates=(4.0, 8.0, 12.0, 14.0, 16.0),
                     engines=("paged_kernel_graphs_packed_gqa_rule", "paged_kernel_graphs_packed_gqa_mixed_m1")),
                dict(workload="dolly15k", n=300, B=128, cap=128, reps=3, rates=(10.0, 20.0, 30.0, 36.0, 40.0),
                     engines=("paged_kernel_graphs_packed_gqa_rule", "paged_kernel_graphs_packed_gqa_rule_mixed"))],
    # Stage 3b (bench/chunked_prefill_prediction.md): prompts split across steps through K6. Closed
    # loop at both B with min_admit=1 and the rule; at B=128 also budgets 128 and 512 (closed, and open
    # at 36 req/s, near capacity) for the TTFT-vs-throughput curve; open loop m1 vs the default.
    "split": [dict(workload="dolly15k", n=1000, B=32, cap=128, reps=3, engines=MIXED_ROUND_ENGINES),
              dict(workload="dolly15k", n=1000, B=128, cap=128, reps=3, engines=MIXED_ROUND_ENGINES + BUDGET_SWEEP),
              dict(workload="dolly15k", n=300, B=32, cap=128, reps=3, rates=(4.0, 8.0, 12.0, 14.0, 16.0),
                   engines=("paged_kernel_graphs_packed_gqa_rule", "paged_kernel_graphs_packed_gqa_mixed_m1")),
              dict(workload="dolly15k", n=300, B=128, cap=128, reps=3, rates=(10.0, 20.0, 30.0, 40.0),
                   engines=("paged_kernel_graphs_packed_gqa_rule", "paged_kernel_graphs_packed_gqa_mixed_m1")),
              dict(workload="dolly15k", n=300, B=128, cap=128, reps=3, rates=(36.0,),
                   engines=("paged_kernel_graphs_packed_gqa_rule", "paged_kernel_graphs_packed_gqa_mixed_m1") + BUDGET_SWEEP)],
    "smoke_split": [dict(workload="dolly15k", n=128, B=b, cap=128, reps=1, engines=MIXED_ROUND_ENGINES)
                    for b in (32, 128)],
    "smoke_mixed": [dict(workload="dolly15k", n=128, B=b, cap=128, reps=1, engines=MIXED_ROUND_ENGINES)
                    for b in (32, 128)]
                   + [dict(workload="dolly15k", n=60, B=32, cap=128, reps=1, rates=(8.0,),
                           engines=("paged_kernel_graphs_packed_gqa_rule", "paged_kernel_graphs_packed_gqa_mixed_m1"))],
    # min_admit sweep on the default engine (bench/min_admit_prediction.md), closed loop, 1000 Dolly
    "admit": [dict(workload="dolly15k", n=1000, B=128, cap=128, reps=3,
                   engines=("paged_kernel_graphs_packed_gqa", "paged_kernel_graphs_packed_gqa_min8",
                            "paged_kernel_graphs_packed_gqa_min16")),
              dict(workload="dolly15k", n=1000, B=32, cap=128, reps=3,
                   engines=("paged_kernel_graphs_packed_gqa", "paged_kernel_graphs_packed_gqa_min8"))],
    "smoke_admit": [dict(workload="dolly15k", n=200, B=128, cap=128, reps=1,
                         engines=("paged_kernel_graphs_packed_gqa", "paged_kernel_graphs_packed_gqa_min8",
                                  "paged_kernel_graphs_packed_gqa_min16")),
                    dict(workload="dolly15k", n=200, B=32, cap=128, reps=1,
                         engines=("paged_kernel_graphs_packed_gqa", "paged_kernel_graphs_packed_gqa_min8"))],
    "smoke_prefill": [dict(workload="dolly15k", n=200, B=32, cap=128, engines=PREFILL_VARIANTS, reps=1)],
    "smoke": [
        dict(workload="gsm8k_test", n=64, B=32, cap=256, engines=("continuous",), reps=1),
        dict(workload="dolly15k", n=64, B=32, cap=256, engines=("continuous",), reps=1),
        dict(workload="dolly15k", n=32, B=16, cap=128,
             engines=("static", "continuous", "paged_gather", "paged_kernel"), reps=1),
        dict(workload="dolly15k", n=64, B=32, cap=128,
             engines=("static", "continuous", "paged_gather", "paged_kernel"), reps=1),
    ],
}


@app.function(gpu="L4", image=image, volumes={"/root/.cache/huggingface": hf_cache, "/ckpt": ckpt},
              timeout=4 * 3600)
def run_job(job: str, specs: list):
    t_start = time.time()
    sys.path.insert(0, "/root/mini_vllm")
    sys.path.insert(0, "/root/mini_vllm/bench")
    from results_io import env_info
    if job == "profile":
        import profile_kernel_engine
        payload = {"profile": profile_kernel_engine.run()}
    elif job == "decode_host":
        import profile_kernel_engine
        payload = {"decode_host": profile_kernel_engine.decode_host_breakdown()}
    elif job in ("mixed_step", "smoke_mixed_step"):
        import profile_kernel_engine
        kw = dict(batch_sizes=(32,), chunks=(0, 64), iters=5) if job.startswith("smoke") else {}
        payload = {"mixed_step": profile_kernel_engine.mixed_step_cost(**kw)}
    elif job == "profile_default":
        import profile_kernel_engine
        payload = {"profile_default": profile_kernel_engine.default_profile()}
    elif job == "profile_graph":
        import profile_kernel_engine
        payload = {"profile_graph": profile_kernel_engine.graph_breakdown()}
    elif job in ("mismatch", "smoke_mismatch"):
        import logprob_mismatch
        payload = {"mismatch": logprob_mismatch.run(**specs[0])}
    elif job in ("first_token", "smoke_first_token"):
        import first_token
        payload = {"first_token": first_token.run(**specs[0])}
    elif job in ("grpo", "smoke_grpo"):
        import grpo_run
        payload = {"grpo": grpo_run.run(**specs[0], commit=ckpt.commit)}
    elif job in ("vllm", "smoke_vllm"):
        import ab_benchmark as ab
        payload = {"benches": [ab.bench(**spec) for spec in specs],
                   "prompt_ids": ab.prompt_ids(ab.load_prompts(specs[0]["workload"], specs[0]["n"]))}
    elif job == "microbench":
        import kernel_microbench
        payload = {"microbench": kernel_microbench.run()}
    elif job in ("sampler_microbench", "smoke_sampler_microbench"):
        import sampler_microbench
        payload = {"sampler_microbench": sampler_microbench.run()}
    elif job == "tests":
        import json, subprocess
        proc = subprocess.run(["python", "-m", "pytest", "-m", "gpu", "-rA", "-p", "no:cacheprovider"],
                              cwd="/root/mini_vllm", capture_output=True, text=True,
                              env={**os.environ, "MINIVLLM_TEST_JSON": "/tmp/tests.json"})
        with open("/tmp/tests.json") as f:
            payload = {"pytest": json.load(f), "pytest_output_tail": proc.stdout[-8000:] + proc.stderr[-4000:]}
    else:
        import ab_benchmark as ab
        payload = {"benches": [ab.bench(**spec) for spec in specs]}
    hf_cache.commit()
    return {"job": job, "env": env_info(), "container_s": time.time() - t_start, **payload}


@app.function(gpu="L4", image=vllm_image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=2 * 3600)
def run_vllm(specs: list, ids: list, configs: tuple):
    t_start = time.time()
    sys.path.insert(0, "/root/mini_vllm/bench")
    import vllm_baseline
    from results_io import env_info
    out = vllm_baseline.run(specs, ids, configs)
    hf_cache.commit()
    return {**out, "env": env_info(), "container_s": time.time() - t_start}


def merge_vllm(out, v):
    """Add vLLM's runs to the engine's benches, so one table per spec holds both sides."""
    out["vllm"] = {k: v[k] for k in ("version", "settings", "env", "container_s")}
    for b, runs in zip(out["benches"], v["runs"]):
        b["runs"] += runs
        b["config"]["engines"] += list(dict.fromkeys(r["engine"] for r in runs))


@app.local_entrypoint()
def main(job: str = "smoke"):
    from results_io import git_info, write_result
    git = git_info()
    if job not in JOBS and job not in ("profile", "profile_default", "decode_host", "profile_graph", "microbench", "tests", "sampler_microbench",
                                       "mixed_step", "smoke_mixed_step",
                                       "smoke_sampler_microbench"):
        raise SystemExit(f"unknown job {job!r}")
    if not job.startswith("smoke") and git["dirty"]:
        raise SystemExit(f"refusing a non-smoke run from a dirty tree: {git['dirty_files']}")
    t = time.time()
    specs = JOBS.get(job, [])
    if job == "grpo":
        # keyed by commit: a retry of the same code resumes, a new commit starts fresh
        specs = [dict(specs[0], ckpt_dir=f"/ckpt/{job}-{git['sha'][:12]}")]
    out = run_job.remote(job, specs)
    if job in ("vllm", "smoke_vllm"):
        # After the engine, not beside it: vLLM needs the token ids the engine's harness built.
        # Each side is its own call and is written as it finishes (bench_<job>_part_<side>_*.json,
        # which report.py's bench_<job>_<digits> glob skips), so a run cut short keeps what it
        # finished (the side in flight is lost if the local client dies: its result returns to the
        # client); launch with `modal run --detach` so a local heartbeat failure doesn't stop the app.
        import vllm_baseline
        ids = out.pop("prompt_ids")
        print(f"wrote {write_result(f'bench_{job}_part_engine', out, git=git)}", flush=True)
        parts = []
        for cfg in ("vllm_shipped", "vllm_matched"):
            parts.append(run_vllm.remote(specs, ids, (cfg,)))
            print(f"wrote {write_result(f'bench_{job}_part_{cfg}', parts[-1], git=git)}", flush=True)
        merge_vllm(out, vllm_baseline.combine(parts))
        out["container_s"] += out["vllm"]["container_s"]
    out["local_wall_s"] = time.time() - t
    traces = out.get("profile", {}).pop("traces_gz_b64", {})
    if traces:
        from profile_kernel_engine import attach_attribution
        attach_attribution(out["profile"], traces)
    path = write_result(f"bench_{job}", out, git=git)
    import base64
    for label, b64 in traces.items():
        with open(path.replace(".json", f".{label}.trace.json.gz"), "wb") as f:
            f.write(base64.b64decode(b64))
    print(f"wrote {path} (container {out['container_s'] / 60:.1f} GPU-min)")
