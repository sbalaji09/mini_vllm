"""Seeded bugs in the decode step's lean host path (DecodeGraphs.call_lean and
PagedKernelEngine._decode_step_lean), each run on an L4 against the lean-path GPU tests. Every bug
must fail the tests by assertion; the clean code must pass.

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
    # tokens right, each row recording another row's logprob: only the logprob comparison sees it
    "logprobs assigned to the wrong rows after the single sync": (
        "        for r, tid, lpi in zip(live, ids, lps):",
        "        for r, tid, lpi in zip(live, ids, lps[::-1]):"),
}
TARGET = "paged_kernel_engine.py"
TESTS = ["tests/test_kernel_engine.py", "-k", "call_lean or lean_host"]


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
        p = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml=/tmp/seeds.xml",
                            *TESTS], cwd="/root/mini_vllm", capture_output=True, text=True)
        # each failure's test name and the first line of its message, from the JUnit report (the
        # terminal summary truncates messages)
        # <error> is a setup or teardown exception, which proves no more than a raise in the test
        failed = [(case.get("name"), f.get("message", "").splitlines()[0] if f.get("message") else "")
                  for case in ET.parse("/tmp/seeds.xml").iter("testcase")
                  for tag in ("failure", "error") for f in case.findall(tag)]
        out[name] = {"pytest_exit": p.returncode, "summary": p.stdout.strip().splitlines()[-1], "failed": failed}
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
