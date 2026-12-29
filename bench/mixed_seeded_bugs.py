"""Seeded bugs in the mixed step (prompts riding whole on decode steps), each run on CPU against
tests/test_cpu_equivalence.py::test_mixed_steps_match_separate_prefill. Every bug must fail that test
by assertion; the clean code must pass. Each run mutates a copy of the repo, never the working tree.
Loads the model once per run (~11 GB), one run at a time.

    python bench/mixed_seeded_bugs.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
from results_io import write_result  # noqa: E402

MUTATIONS = {
    "mask crosses prompts in the chunk": (
        "    mask = ((c_seg[:, None] == c_seg[None, :]) & (idx[:, None] >= idx[None, :]))[None, None]",
        "    mask = (idx[:, None] >= idx[None, :])[None, None]"),
    "positions don't restart per prompt": (
        "        pos += range(len(p))",
        "        pos += range(len(pos), len(pos) + len(p))"),
    "logits read one token early": (
        "        last.append(len(ids) - 1)",
        "        last.append(len(ids) - 2)"),
}
TARGET = "paged_kernel_engine.py"
TEST = "tests/test_cpu_equivalence.py::test_mixed_steps_match_separate_prefill"


def run(src_dir):
    xml = os.path.join(src_dir, "seeds.xml")
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", TEST],
                       cwd=src_dir, capture_output=True, text=True)
    # <error> is a setup or teardown exception, which proves no more than a raise in the test
    failed = [(case.get("name"), (f.get("message") or "").splitlines()[0] if f.get("message") else "")
              for case in (ET.parse(xml).iter("testcase") if os.path.exists(xml) else [])
              for tag in ("failure", "error") for f in case.findall(tag)]
    return {"pytest_exit": p.returncode, "summary": (p.stdout.strip().splitlines() or [""])[-1], "failed": failed}


def main():
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "repo")
        shutil.copytree(ROOT, src, ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "results", ".pytest_cache"))
        path = os.path.join(src, TARGET)
        clean = open(path).read()
        for name, (old, new) in [("none (clean)", ("", ""))] + list(MUTATIONS.items()):
            assert not old or clean.count(old) == 1, name
            open(path, "w").write(clean.replace(old, new) if old else clean)
            out[name] = run(src)
            print(f"{name:40s} {out[name]['summary']}", flush=True)
    path = write_result("tests_cpu_mixed_seeded_bugs", {"test": TEST, "runs": out})
    print(f"wrote {path}")
    # pytest exits 0 when the test passed and 1 when it failed; anything else means no assertion ran
    assert out["none (clean)"]["pytest_exit"] == 0, "the clean code fails its own test"
    survived = [k for k, v in out.items() if k != "none (clean)" and (v["pytest_exit"] != 1 or not v["failed"])]
    assert not survived, f"seeded bugs the test did not catch: {survived}"
    raised = {k: [f for f in v["failed"] if not f[1].startswith(("AssertionError", "assert "))]
              for k, v in out.items() if k != "none (clean)"}
    assert not any(raised.values()), f"failures that are not assertions (the mutation broke the code): {raised}"


if __name__ == "__main__":
    main()
