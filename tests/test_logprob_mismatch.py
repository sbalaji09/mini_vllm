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
        # measured 0 of 32 in fp32; misaligned engine ranks would flip almost every token
        assert s["rank_flips"]["n"] == result["tokens"]["output_tokens"]
        assert s["rank_flips"]["rank_differs"] < 0.05 and s["rank_flips"]["top1_differs"] < 0.05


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


def test_ranks_from_logits_counts_strictly_greater_and_ties_share_a_rank():
    from logprob_mismatch import ranks_from_logits
    logits = torch.tensor([[1.0, 3.0, 3.0, 0.5], [2.0, 1.0, 0.0, -1.0]])
    rank, top = ranks_from_logits(logits, torch.tensor([2, 3]))
    assert rank.tolist() == [0, 3]          # tied for the top; last of four
    assert top.tolist() == [1, 0]           # argmax takes the first of tied maxima


def test_rank_flip_stats_on_known_flips():
    """Ten sampled tokens: ranks differ at 3 of them, the argmax differs at 2, and at 1 of those
    the sampled token was the engine's argmax but not the trainer's."""
    from logprob_mismatch import rank_flip_stats
    tokens = torch.arange(10)
    engine_top = tokens.clone()
    engine_top[5:] = 99                     # tokens 0-4 were the engine's argmax
    trainer_top = engine_top.clone()
    trainer_top[[0, 7]] = 42                # top-1 differs at 2 tokens; token 0 was the engine's top only
    engine_rank = torch.zeros(10, dtype=torch.long)
    engine_rank[5:] = 3
    trainer_rank = engine_rank.clone()
    trainer_rank[[0, 6, 7]] += 1            # rank differs at 3 tokens
    s = rank_flip_stats(engine_rank, engine_top, trainer_rank, trainer_top, tokens)
    assert s == {"n": 10, "rank_differs": 0.3, "top1_differs": 0.2, "sampled_engine_top1_not_trainer_top1": 0.1}
