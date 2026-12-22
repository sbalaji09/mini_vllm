"""
Provenance for every committed number: git state (read locally, where .git lives) and the
runtime environment (read where the work ran, e.g. inside the Modal container).
"""
import datetime, json, os, platform, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "bench", "results")


def git_info():
    def git(*args):
        return subprocess.check_output(["git", "-C", ROOT, *args], text=True).strip()
    # bench/results is excluded so writing one result doesn't mark the next run dirty.
    dirty = [line for line in git("status", "--porcelain").splitlines()
             if "bench/results/" not in line]
    return {"sha": git("rev-parse", "HEAD"), "dirty": bool(dirty), "dirty_files": dirty}


def _cpu_model():
    # The engines are host-bound (Python dispatch per step), so host CPU speed moves the numbers.
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or None


def env_info():
    import importlib.metadata as md
    import torch
    info = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu": _cpu_model(), "cpu_count": os.cpu_count(),
    }
    for pkg in ("triton", "transformers", "tokenizers", "numpy", "vllm"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info[pkg] = None
    return info


def write_result(name, payload, git=None):
    """Write bench/results/<name>_<UTC timestamp>.json and return its path."""
    os.makedirs(RESULTS, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = os.path.join(RESULTS, f"{name}_{ts}.json")
    doc = {"name": name, "written_utc": ts, "git": git or git_info(), **payload}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    return path
