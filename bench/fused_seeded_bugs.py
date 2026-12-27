"""Seeded bugs in the fused q/k/v and gate/up GEMMs (paged_kernel_engine.fuse_weights and the
fused decode path), each run on an L4 against the fused-path GPU tests: graph vs eager, the
fused-vs-unfused greedy comparison, the capture guard, and GRPO's weight sync reaching fused
graphs. Every bug must fail the tests by assertion; the clean code must pass.

    modal run bench/fused_seeded_bugs.py

Mutates only the container's copy of the repo. Self-contained, because Modal re-imports this file
inside the container, where bench/modal_run.py is not importable."""
import os

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = modal.App("mini-vllm-fused-seeds")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_pyproject(f"{ROOT}/pyproject.toml", optional_dependencies=["test"])
    .add_local_dir(ROOT, "/root/mini_vllm",
                   ignore=[".venv", ".git", "**/__pycache__", "bench/results", ".pytest_cache"])
)

MUTATIONS = {
    "HF weights are copies, not views of the fused tensor": (
        "                p.weight.data, p.bias.data = w[start:start + n], b[start:start + n]",
        "                p.weight.data, p.bias.data = w[start:start + n].clone(), b[start:start + n].clone()"),
    "k and v swapped in the fused split": (
        "            q, k, v = (t.view(shp).transpose(1, 2) for t in (q, k, v))",
        "            q, v, k = (t.view(shp).transpose(1, 2) for t in (q, k, v))"),
    "fused tensor built after graph capture is allowed": (
        "    if len(_live_graphs):",
        "    if False:"),
}
TARGET = "paged_kernel_engine.py"
TESTS = ["tests/test_kernel_engine.py", "tests/test_grpo_gpu.py",
         "-k", "(fused or fusing_after) and not logits_vs_hf"]   # the fp32-reference logits test is slow and redundant here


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
    path = write_result("bench_fused_seeded_bugs", {"runs": out})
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
    assert any("fusing_after" in f[0] for f in out["fused tensor built after graph capture is allowed"]["failed"]), \
        "the capture guard's test did not catch fusing after capture"
