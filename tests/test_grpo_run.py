"""bench/grpo_run.py end to end on CPU with the real model at tiny sizes: a run interrupted and
resumed from its checkpoint matches an uninterrupted one, says where it resumed, and leaves the
shared model's base weights as it found them."""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="CPU test; the GPU run is `--job grpo`")

TIMING = {"rollout_s", "train_s", "sync_s", "peak_gpu_mb", "eval_s"}
SIZES = dict(n_prompts=2, group=4, cap=8, eval_every=1, eval_n=2, B=8, max_tokens=1024, lr=1e-4)


def _strip(rows):
    return [{k: v for k, v in r.items() if k not in TIMING} for r in rows]


def test_resume_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    import zlib
    import grpo_run, gsm8k
    from engine import model
    # reward from the text alone (deterministic across runs), mixed within groups so steps train
    monkeypatch.setattr(gsm8k, "reward", lambda text, gold: float(zlib.crc32(text.encode()) % 2))
    base = [p.detach().clone() for p in model.model.layers[0].mlp.parameters()]

    # 3 steps, interrupted after 1: step 2's numbers depend on step 1's update, which uses the
    # restored optimizer state
    whole = grpo_run.run(steps=3, **SIZES)
    grpo_run.run(steps=1, ckpt_dir=str(tmp_path), **SIZES)
    resumed = grpo_run.run(steps=3, ckpt_dir=str(tmp_path), **SIZES)
    again = grpo_run.run(steps=3, ckpt_dir=str(tmp_path), **SIZES)

    assert all(s.get("trained_samples") for s in whole["log"]), "a step trained nothing; the test exercised less"
    assert all(s["sync_s"] > 0 for s in whole["log"])
    assert whole["resumed_from"] == 0 and resumed["resumed_from"] == 1 and again["resumed_from"] == 3
    assert _strip(resumed["log"]) == _strip(whole["log"])
    assert _strip(resumed["evals"]) == _strip(whole["evals"])
    # `again` only re-runs the final eval; its loop time must still include every logged step
    assert again["loop_s"] > sum(s["rollout_s"] + s["train_s"] for s in again["log"])
    assert all(torch.equal(a, b) for a, b in zip(base, model.model.layers[0].mlp.parameters()))


def test_a_rollout_that_fails_raises_its_own_error_and_restores_the_base_weights(monkeypatch):
    """An error mid-rollout leaves requests in the engine. The run's cleanup must not turn that
    into a 'weights written with requests in flight' error, and must put the shared model's base
    weights back (they are a module global: whatever runs next in the process uses them)."""
    import zlib
    import grpo_run, gsm8k
    import paged_kernel_engine as pke
    from engine import model
    monkeypatch.setattr(gsm8k, "reward", lambda text, gold: float(zlib.crc32(text.encode()) % 2))
    base = [p.detach().clone() for p in model.model.layers[0].mlp.parameters()]
    import grpo
    real_step, real_train, state = pke.PagedKernelEngine._decode_step, grpo.train_step, {"trained": 0, "after": 0}

    def train(model, lora, *a, **k):   # count training steps: the failure must come after a merge
        assert isinstance(lora.engine, pke.PagedKernelEngine), "run() must give the LoRA its engine"
        state["trained"] += 1
        return real_train(model, lora, *a, **k)

    def failing(self):
        if state["trained"]:
            state["after"] += 1
            if state["after"] > 2:     # two decode steps into the rollout after the first update
                raise MemoryError("simulated CUDA OOM mid-rollout")
        return real_step(self)

    monkeypatch.setattr(grpo, "train_step", train)
    monkeypatch.setattr(pke.PagedKernelEngine, "_decode_step", failing)
    with pytest.raises(MemoryError, match="simulated"):
        # eval only at step 0, so the decode steps after the first update are step 1's rollout
        # and B=4 for two groups of 4: one group is still waiting when the failure hits
        grpo_run.run(steps=3, **{**SIZES, "eval_every": 10, "B": 4})
    assert state["trained"] == 1
    assert all(torch.equal(a, b) for a, b in zip(base, model.model.layers[0].mlp.parameters()))
