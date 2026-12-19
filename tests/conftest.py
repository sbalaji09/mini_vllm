"""
Shared test plumbing.

- Puts the repo root and bench/ on sys.path (modules are flat files, not a package).
- `gpu`-marked tests are skipped when CUDA is absent. Run them on an L4 with
  `modal run bench/modal_run.py --job tests`.
- The `measure` fixture is a dict a test fills with the numbers it measured (errors,
  agreement rates). With MINIVLLM_TEST_JSON set, the session writes every outcome and
  measurement there; with MINIVLLM_TEST_RESULT set (local runs), it also writes
  bench/results/<name>_<timestamp>.json with git and environment provenance.
"""
import json, os, sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

MEASUREMENTS, OUTCOMES = {}, {}


def pytest_collection_modifyitems(config, items):
    import torch
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs CUDA; run `modal run bench/modal_run.py --job tests`")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def measure(request):
    return MEASUREMENTS.setdefault(request.node.name, {})


def pytest_runtest_logreport(report):
    if report.when == "call" or (report.when == "setup" and report.outcome != "passed"):
        OUTCOMES[report.nodeid] = {"outcome": report.outcome, "duration_s": round(report.duration, 3)}


def pytest_sessionfinish(session, exitstatus):
    doc = {"exit_status": int(exitstatus), "outcomes": OUTCOMES, "measurements": MEASUREMENTS}
    if os.environ.get("MINIVLLM_TEST_JSON"):
        with open(os.environ["MINIVLLM_TEST_JSON"], "w") as f:
            json.dump(doc, f, indent=1)
    if os.environ.get("MINIVLLM_TEST_RESULT"):
        from results_io import env_info, write_result
        path = write_result(os.environ["MINIVLLM_TEST_RESULT"], {"env": env_info(), **doc})
        print(f"\nwrote {path}")
