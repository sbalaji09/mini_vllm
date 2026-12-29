"""Seeded bugs in K6 (paged_attention.paged_prefill_gqa_kernel), each run against
tests/test_kernels.py -k k6 on an L4. Every bug must fail the tests; the clean kernel must pass.

    modal run bench/k6_seeded_bugs.py

Mutates only the container's copy of the repo. Self-contained, because Modal re-imports this file
inside the container, where bench/modal_run.py is not importable."""
import os

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = modal.App("mini-vllm-k6-seeds")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_pyproject(f"{ROOT}/pyproject.toml", optional_dependencies=["test"])
    .add_local_dir(ROOT, "/root/mini_vllm",
                   ignore=[".venv", ".git", "**/__pycache__", "bench/results", ".pytest_cache"])
)

MUTATIONS = {
    "causal mask off by one: a token can't see itself": (
        "(tok[None, :] <= q_pos[:, None])", "(tok[None, :] < q_pos[:, None])"),
    "causal mask off by one: a token sees the next": (
        "(tok[None, :] <= q_pos[:, None])", "(tok[None, :] <= q_pos[:, None] + 1)"),
    "every segment starts at position 0": (
        "        q_start = tl.load(start_ptr + seg)", "        q_start = 0 * tl.load(start_ptr + seg)"),
    "reads KV head 0 for every group": (
        "kv_rows = phys[:, None] * stride_blk + kv_head * stride_h", "kv_rows = phys[:, None] * stride_blk + 0 * stride_h"),
    "drops the softmax rescale of acc": (
        "                acc = acc * corr[:, None] + tl.dot(p.to(v.dtype), v)", "                acc = acc + tl.dot(p.to(v.dtype), v)"),
}


@app.function(gpu="L4", image=image, timeout=1800, retries=0)
def seeded():
    import subprocess
    import xml.etree.ElementTree as ET
    path = "/root/mini_vllm/paged_attention.py"
    clean = open(path).read()
    out = {}
    for name, (old, new) in [("none (clean)", ("", ""))] + list(MUTATIONS.items()):
        src = clean if not old else clean.replace(old, new)
        assert not old or src != clean, name
        open(path, "w").write(src)
        p = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml=/tmp/k6.xml",
                            "tests/test_kernels.py", "-k", "k6"], cwd="/root/mini_vllm", capture_output=True, text=True)
        # each failure's test name and the first line of its message, from the JUnit report (the
        # terminal summary truncates messages)
        # <error> is a setup or teardown exception, which proves no more than a raise in the test
        failed = [(case.get("name"), f.get("message", "").splitlines()[0] if f.get("message") else "")
                  for case in ET.parse("/tmp/k6.xml").iter("testcase")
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
    path = write_result("bench_k6_seeded_bugs", {"runs": out})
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
