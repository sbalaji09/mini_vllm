"""bench/first_token.py on CPU. In fp32 every way of prefilling a prompt (batched and left-padded,
alone, copies, the trainer's right-padded forward) must give the same first-token distribution
to rounding; attending to padding or reading the wrong row is off by whole nats. (A uniform shift
of position ids is not a bug: RoPE depends only on relative positions.) The entropy matching is
checked on synthetic data with known answers."""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="CPU test; the GPU run is `--job first_token`")


def test_every_prefill_path_agrees_in_fp32():
    import json
    import first_token
    r = first_token.run(n_prompts=4, pad=5, rollout_prompts=2, group=2, cap=4, micro_batch=2)
    assert any(p > 0 for _, p in r["engine_batched_shapes"]), "no prompt was left-padded; the test exercised less"
    for name, s in r["vs_fp32"].items():
        assert s["sampled_max_abs"] < 1e-4 and s["tv_max"] < 1e-4, (name, s)   # measured <= 2e-5
    e = r["entropy_curve"]
    assert e["token0"]["mean_abs"] < 1e-4 and e["decode"]["mean_abs"] < 1e-4
    assert sum(e["prefill_batch_sizes"]) == 2
    json.dumps(r)


def test_trainer_path_is_the_trainers_logprob():
    import first_token, grpo
    from engine import model
    prompts = first_token._prompt_ids(3)
    d = first_token.trainer_first_token(model, prompts, micro_batch=2)
    with torch.no_grad():
        want = grpo.token_logprobs(model, [(p, [p[-1]]) for p in prompts])
    got = torch.stack([d[i, p[-1]] for i, p in enumerate(prompts)])
    assert torch.allclose(got, want, atol=1e-4), (got - want).abs().max()


def test_entropy_matching_on_known_data():
    from first_token import entropy_matched
    # decode tokens at bin centres 0.125, 0.625, 1.375 with |delta| = 0.01 * entropy
    dec_ent = torch.tensor([0.125, 0.625, 1.375]).repeat(10)
    # token 0 of 4 prompts x 2 samples (siblings share an entropy), in the 0.625 and 1.375 bins
    t0_ent = torch.tensor([0.625, 0.625, 1.375, 1.375, 1.375, 1.375, 0.625, 0.625])
    t0_prompt = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    ent = torch.cat([dec_ent, t0_ent])
    pos = torch.cat([torch.arange(1, 31), torch.zeros(8, dtype=torch.long)])
    prompt = torch.cat([torch.full((30,), 9), t0_prompt])

    same = entropy_matched(0.01 * ent, ent, pos, prompt)
    assert same["matched"]["prompts"] == 4
    assert abs(same["matched"]["diff"]) < 1e-6
    by_lo = {b["entropy_lo"]: b for b in same["bins"]}
    assert by_lo[1.25]["token0"] == {"n": 4, "prompts": 2, "mean_abs": pytest.approx(0.01375), "mean_entropy": 1.375}
    assert by_lo[0.0]["token0"]["n"] == 0 and by_lo[0.0]["decode"]["n"] == 10

    # token 0 twice as far off as decode tokens of its entropy: observed - predicted is known
    delta = torch.cat([0.01 * dec_ent, 0.02 * t0_ent])
    twice = entropy_matched(delta, ent, pos, prompt)["matched"]
    assert twice["diff"] == pytest.approx(0.01 * (0.625 + 1.375 + 1.375 + 0.625) / 4)
