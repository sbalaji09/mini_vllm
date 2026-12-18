"""The logprob-mismatch script end to end on CPU, tiny sizes. CPU runs fp32 everywhere, so
the engine's logprobs and a teacher-forced HF forward are the same function up to reduction
order (kernel-engine tests measured ~2.4e-5 max); a wrong output position or misaligned target
moves them by whole nats."""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="CPU test; the GPU run is `--job mismatch`")

# Measured here: max 2.2e-5. 1e-3 is 45x that; an off-by-one output position gives max ~32.
FP32_MAX_ABS = 1e-3


@pytest.fixture(scope="module")
def result():
    import logprob_mismatch
    return logprob_mismatch.run(n_prompts=2, group_size=2, B=4, cap=8, micro_batch=2, rerun_sequences=2)


def test_fp32_trainer_matches_engine(result, measure):
    for name in ("bf16", "fp32"):   # on CPU both are the fp32 model as loaded
        s = result["trainer"][name]
        measure[name] = {"max_abs": s["max_abs"], "mean_abs": s["mean_abs"]}
        assert s["n"] == result["tokens"]["output_tokens"] > 0
        assert s["max_abs"] < FP32_MAX_ABS
        assert s["frac_ratio_outside_clip"] == 0


def test_buckets_cover_every_token(result):
    s = result["trainer"]["fp32"]
    assert sum(b["n"] for b in s["by_position"].values() if b) == s["n"]
    assert sum(b["n"] for b in s["by_source"].values() if b) == s["n"]
    assert s["by_source"]["prefill (position 0)"]["n"] == result["tokens"]["sequences"]


def test_batch_composition_compares_same_seeds(result):
    c = result["batch_composition"]
    assert c["n_sequences"] == 2 and c["tokens_compared"] > 0
    assert c["max_abs"] < FP32_MAX_ABS


def test_result_is_json_serializable(result):
    import json
    json.dumps(result)
