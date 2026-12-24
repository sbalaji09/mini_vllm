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
    "every token of a tile reads the tile's first block": ("phys = tl.load(bt_row + tok // BLOCK_SIZE", "phys = tl.load(bt_row + start // BLOCK_SIZE"),
    "attends one token past the end": ("        mask_t = tok < seq_len\n        phys = tl.load(bt_row + tok", "        mask_t = tok <= seq_len\n        phys = tl.load(bt_row + tok"),
}


@app.function(gpu="L4", image=image, timeout=1800, retries=0)
def seeded():
    import subprocess
    path = "/root/mini_vllm/paged_attention.py"
    clean = open(path).read()
    out = {}
    for name, (old, new) in [("none (clean)", ("", ""))] + list(MUTATIONS.items()):
        src = clean if not old else clean.replace(old, new)
        assert not old or src != clean, name
        open(path, "w").write(src)
        p = subprocess.run(["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_kernels.py", "-k", "k5"],
                           cwd="/root/mini_vllm", capture_output=True, text=True)
        out[name] = p.stdout.strip().splitlines()[-1]
    open(path, "w").write(clean)
    return out


@app.local_entrypoint()
def seeds_main():
    for k, v in seeded.remote().items():
        print(f"{k:55s} {v}")
