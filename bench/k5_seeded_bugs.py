"""Seeded bugs in K5 (paged_attention.paged_decode_gqa_kernel), each run against
tests/test_kernels.py -k k5 on an L4. Every bug must fail the tests; the clean kernel must pass.

    modal run bench/k5_seeded_bugs.py

Mutates only the container's copy of the repo. Self-contained, because Modal re-imports this file
inside the container, where bench/modal_run.py is not importable."""
import os

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = modal.App("mini-vllm-k5-seeds")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_pyproject(f"{ROOT}/pyproject.toml", optional_dependencies=["test"])
    .add_local_dir(ROOT, "/root/mini_vllm",
                   ignore=[".venv", ".git", "**/__pycache__", "bench/results", ".pytest_cache"])
)

MUTATIONS = {
    "reads KV head 0 for every group": ("rows = phys[:, None] * stride_blk + kv_head * stride_h", "rows = phys[:, None] * stride_blk + 0 * stride_h"),
    "drops the softmax rescale of acc": ("acc = acc * corr[:, None] + tl.dot(", "acc = acc + tl.dot("),
    "every token of a tile reads the tile's first block": ("phys = tl.load(bt_row + tok // BLOCK_SIZE", "phys = tl.load(bt_row + (tok - offs_t) // BLOCK_SIZE"),
    # depends on another row, so padding rows change a real row's output
    "every row reads the last row's length": ("    seq_len = tl.load(seqlen_ptr + pid_r)\n    bt_row = bt_ptr + pid_r * stride_btr\n    TILE",
                                              "    seq_len = tl.load(seqlen_ptr + tl.num_programs(0) - 1)\n    bt_row = bt_ptr + pid_r * stride_btr\n    TILE"),
    "attends one token past the end": ("        mask_t = tok < seq_len\n        phys = tl.load(bt_row + tok", "        mask_t = tok <= seq_len\n        phys = tl.load(bt_row + tok"),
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
        p = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml=/tmp/k5.xml",
                            "tests/test_kernels.py", "-k", "k5"], cwd="/root/mini_vllm", capture_output=True, text=True)
        # each failure's test name and the first line of its message, from the JUnit report (the
        # terminal summary truncates messages)
        # <error> is a setup or teardown exception, which proves no more than a raise in the test
        failed = [(case.get("name"), f.get("message", "").splitlines()[0] if f.get("message") else "")
                  for case in ET.parse("/tmp/k5.xml").iter("testcase")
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
    path = write_result("bench_k5_seeded_bugs", {"runs": out})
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
    assert any("real_rows" in f[0] for f in out["every row reads the last row's length"]["failed"]), \
        "the padding/width test did not catch a row reading another row's length"
