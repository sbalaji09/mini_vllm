"""bench/first_token.py on CPU at tiny sizes. In fp32 every way of prefilling a prompt (batched
and left-padded, alone, copies, the trainer's right-padded forward) must give the same
first-token distribution to rounding; a wrong position, mask or row would be off by whole nats."""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="CPU test; the GPU run is `--job first_token`")


def test_every_prefill_path_agrees_in_fp32():
    import json
    import first_token
    r = first_token.run(n_prompts=4, pad=5, rollout_prompts=2, group=2, cap=4, micro_batch=2, bins=2)
    assert any(p > 0 for _, p in r["engine_batched_shapes"]), "no prompt was left-padded; the test exercised less"
    for name, s in r["vs_fp32"].items():
        assert s["sampled_max_abs"] < 1e-4 and s["tv_max"] < 1e-4, (name, s)   # measured <= 2e-5
    assert r["entropy_curve"]["token0"]["mean_abs"] < 1e-4
    json.dumps(r)
