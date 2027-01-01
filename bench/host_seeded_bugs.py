"""Seeded bugs in the decode step's host path (DecodeGraphs.__call__'s input fill), each run on an
L4 against the graph-vs-eager logits test, the batch-shrink padding-row test and the long-prompt
mixed-graph test. Every bug must fail
the tests by assertion; the clean code must pass. (A logprob recorded for the wrong row is caught on CPU by
tests/test_kernel_engine_rl.py::test_logprobs_match_teacher_forced_recompute.)

    modal run bench/host_seeded_bugs.py
"""
import os

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = modal.App("mini-vllm-host-seeds")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_pyproject(f"{ROOT}/pyproject.toml", optional_dependencies=["test"])
    .add_local_dir(ROOT, "/root/mini_vllm",
                   ignore=[".venv", ".git", "**/__pycache__", "bench/results", ".pytest_cache"])
)

MUTATIONS = {
    "block table one block short": (
        "            bn[i, :len(t.block_ids)] = t.block_ids",
        "            bn[i, :len(t.block_ids) - 1] = t.block_ids[:-1]"),
    "last-token ids reversed": (
        "        tn[:R, 0] = last_ids",
        "        tn[:R, 0] = last_ids[::-1]"),
    "padding rows keep stale block tables": (
        "        bn.fill(self.scratch)\n",
        ""),
    # a step that samples nothing (only non-final prompt chunks) never syncs, so the next fill
    # overwrites pinned buffers the last step's copies have not read yet
    "fill doesn't wait for the last call's input copies": (
        "        self.inputs_copied.synchronize()\n",
        ""),
}
TARGET = "paged_kernel_engine.py"
TESTS = ["tests/test_kernel_engine.py", "-k",
         "cuda_graph_logits_vs_eager or padding_rows_after_shrink or long_prompt_alone_through_mixed_graphs"]


@app.function(gpu="L4", image=image, timeout=1800, retries=0)
def seeded():
    import subprocess
    import xml.etree.ElementTree as ET
    path = f"/root/mini_vllm/{TARGET}"
    clean = open(path).read()
    out = {}
    for name, (old, new) in [("none (clean)", ("", ""))] + list(MUTATIONS.items()):
        src = clean if not old else clean.replace(old, new)
        assert not old or src != clean, name
        open(path, "w").write(src)
        if os.path.exists("/tmp/seeds.xml"):
            os.remove("/tmp/seeds.xml")   # a crashed run writes none; never read the last run's
        p = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml=/tmp/seeds.xml",
                            *TESTS], cwd="/root/mini_vllm", capture_output=True, text=True)
        # each failure's test name and the first line of its message, from the JUnit report (the
        # terminal summary truncates messages)
        # <error> is a setup or teardown exception, which proves no more than a raise in the test
        failed = [(case.get("name"), f.get("message", "").splitlines()[0] if f.get("message") else "")
                  for case in (ET.parse("/tmp/seeds.xml").iter("testcase") if os.path.exists("/tmp/seeds.xml") else [])
                  for tag in ("failure", "error") for f in case.findall(tag)]
        out[name] = {"pytest_exit": p.returncode, "summary": (p.stdout.strip().splitlines() or [""])[-1], "failed": failed}
    open(path, "w").write(clean)
    return out


@app.local_entrypoint()
def seeds_main():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "bench"))
    from results_io import write_result
    out = seeded.remote()
    for k, v in out.items():
        print(f"{k:55s} {v['summary']}")
    path = write_result("bench_host_seeded_bugs", {"runs": out})
    print(f"wrote {path}")
    # pytest exits 0 when every selected test passed and 1 when some failed; anything else (2 for
    # an import error, 5 for no tests selected) means no assertion ran
    assert out["none (clean)"]["pytest_exit"] == 0, "the clean kernel fails its own tests"
    survived = [k for k, v in out.items() if k != "none (clean)" and (v["pytest_exit"] != 1 or not v["failed"])]
    assert not survived, f"seeded bugs the tests did not catch: {survived}"
    # a mutation that doesn't compile fails every test by exception: that proves nothing, so every
    # failure must be an assertion
    raised = {k: [f for f in v["failed"] if not f[1].startswith(("AssertionError", "assert "))]
              for k, v in out.items() if k != "none (clean)"}
    assert not any(raised.values()), f"failures that are not assertions (mutation broke the kernel): {raised}"
