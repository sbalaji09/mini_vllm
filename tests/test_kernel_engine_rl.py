"""Kernel-engine behaviour the RL rollout loop relies on: stopping, run() bookkeeping, the
max_new_tokens cap, and prompt forms. CPU (the engine's torch attention path), greedy."""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="CPU behaviour tests; GPU suite covers numerics")

PROMPT = "Name three primary colors."


def _engine(**kw):
    from paged_kernel_engine import PagedKernelEngine
    return PagedKernelEngine(**{"max_batch_size": 4, "num_blocks": 256, **kw})


def _greedy(prompt=PROMPT, n=8):
    eng = _engine()
    r = eng.submit(prompt, max_new_tokens=n)
    eng.run()
    return r.output_ids


def test_eos_ids_are_both_qwen_end_tokens():
    from paged_kernel_engine import EOS_IDS
    assert EOS_IDS == {151643, 151645}
    assert all(type(t) is int for t in EOS_IDS)


@pytest.mark.parametrize("stop_at", [0, 3])   # 0: first token, from prefill; 3: a decode step
def test_any_eos_id_stops_generation(monkeypatch, stop_at):
    import paged_kernel_engine as pke
    ref = _greedy()
    assert ref[stop_at] not in ref[:stop_at]
    monkeypatch.setattr(pke, "EOS_IDS", pke.EOS_IDS | {ref[stop_at]})
    assert _greedy() == ref[:stop_at + 1]


def test_max_new_tokens_one_yields_one_token():
    eng = _engine()
    single = eng.submit(PROMPT, max_new_tokens=1)
    group = eng.submit_group(PROMPT, 3, max_new_tokens=1)
    eng.run()
    assert [len(r.output_ids) for r in [single, *group]] == [1, 1, 1, 1]
    assert eng.kv.allocator.num_free() == 256


def test_run_returns_only_this_calls_completions():
    eng = _engine()
    a = eng.submit(PROMPT, max_new_tokens=2)
    assert [r.id for r in eng.run()] == [a.id]
    b = eng.submit("Hi.", max_new_tokens=2)
    assert [r.id for r in eng.run()] == [b.id]
    assert eng.run() == []


def test_prompt_forms_agree():
    from engine import tok
    msgs = [{"role": "user", "content": PROMPT}]
    ids = tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))["input_ids"]
    eng = _engine()
    reqs = [eng.submit(PROMPT, max_new_tokens=6), eng.submit(msgs, max_new_tokens=6),
            eng.submit(ids, max_new_tokens=6), *eng.submit_group(ids, 2, max_new_tokens=6)]
    eng.run()
    assert len({tuple(r.prompt_ids) for r in reqs}) == 1
    assert len({tuple(r.output_ids) for r in reqs}) == 1


def test_system_message_changes_the_prompt():
    eng = _engine()
    r = eng.submit([{"role": "system", "content": "Answer in French."},
                    {"role": "user", "content": PROMPT}], max_new_tokens=1)
    plain = eng.submit(PROMPT, max_new_tokens=1)
    eng.run()
    assert r.prompt_ids != plain.prompt_ids


# ---- sampling and logprobs ----

def _fake_reqs(n, temperature, top_p, seed=0):
    from types import SimpleNamespace
    from paged_kernel_engine import _generator
    return [SimpleNamespace(temperature=temperature, top_p=top_p, generator=_generator(seed + i))
            for i in range(n)]


def test_sampler_draws_the_truncated_tempered_distribution():
    """20k independent draws from fixed logits: frequencies match softmax(logits/T) restricted
    to the top-p nucleus and renormalized; tokens outside it never appear; the returned
    logprob is log_softmax(logits/T) at the drawn token."""
    from paged_kernel_engine import sample
    sorted_logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0, -3.0])
    T, top_p, n = 0.7, 0.8, 20_000
    p = torch.softmax(sorted_logits / T, -1)
    nucleus_sorted = (p.cumsum(-1) - p) < top_p
    # shuffled into vocab order, so "the k most likely" and "the first k ids" differ
    perm = torch.tensor([3, 5, 0, 4, 1, 2])
    logits, p, nucleus = sorted_logits[perm], p[perm], nucleus_sorted[perm]
    want = torch.where(nucleus, p, 0) / p[nucleus].sum()
    ids, lp = sample(logits.expand(n, -1), _fake_reqs(n, T, top_p))
    freq = torch.bincount(ids, minlength=6).float() / n
    # binomial std at n=20k is <= 0.0036; 0.012 is > 3 sigma
    assert (freq - want).abs().max() < 0.012, (freq, want)
    assert freq[~nucleus].sum() == 0
    assert torch.allclose(lp, torch.log_softmax(logits / T, -1)[ids])


def test_full_distribution_rows_ignore_other_rows_top_p():
    """A top_p=1 row's draws must not depend on whether another row in the batch uses top-p
    (a nucleus pass applied to every row cut the fp32 tail of a broad distribution)."""
    from paged_kernel_engine import sample
    n, V = 500, 151_936
    logits = torch.randn(V, generator=torch.Generator().manual_seed(2)) * 0.5   # broad: long tail
    alone, _ = sample(logits.expand(n, -1), _fake_reqs(n, 1.0, 1.0, seed=3))
    mixed_reqs = _fake_reqs(n, 1.0, 1.0, seed=3) + _fake_reqs(1, 1.0, 0.5, seed=99)
    mixed, _ = sample(logits.expand(n + 1, -1), mixed_reqs)
    assert torch.equal(alone, mixed[:n])


def test_draw_at_the_top_of_the_cdf_stays_in_the_nucleus(monkeypatch):
    """u * total can round up to total; the draw must still land on a token with mass, not on
    the clamp to the last (padded, zero-mass) vocab id. u = 1.0 stands in for that rounding."""
    import paged_kernel_engine as pke
    real_rand = torch.rand
    monkeypatch.setattr(pke.torch, "rand", lambda *a, **k: torch.ones(1, dtype=k.get("dtype", torch.float32)))
    logits = torch.tensor([3.0, -5.0, 2.5, -6.0, -7.0])
    ids, _ = pke.sample(logits[None], _fake_reqs(1, 1.0, 0.9))
    monkeypatch.setattr(pke.torch, "rand", real_rand)
    assert ids.item() in (0, 2), ids


def test_sampler_resolves_a_token_far_below_fp32_resolution(monkeypatch):
    """A token holding ~4e-10 of the mass between two halves: in fp32 its CDF interval has zero
    width and a uniform can't land in it. A float64 draw inside the interval must pick it."""
    import paged_kernel_engine as pke
    logits = torch.tensor([0.0, -21.0, 0.0])
    p = torch.softmax(logits.double(), -1)
    u = (p[0] + p[1] / 2).item()                 # the middle of token 1's interval
    monkeypatch.setattr(pke.torch, "rand", lambda *a, **k: torch.tensor([u], dtype=k.get("dtype", torch.float32)))
    ids, _ = pke.sample(logits[None], _fake_reqs(1, 1.0, 1.0))
    assert ids.item() == 1


def test_sampler_greedy_rows_take_argmax_in_a_mixed_batch():
    from paged_kernel_engine import sample
    logits = torch.randn(4, 50, generator=torch.Generator().manual_seed(1))
    reqs = _fake_reqs(4, 1.0, 1.0)
    reqs[1].temperature = reqs[3].temperature = 0.0
    ids, lp = sample(logits, reqs)
    assert ids[1] == logits[1].argmax() and ids[3] == logits[3].argmax()
    assert torch.allclose(lp, torch.log_softmax(logits, -1).gather(1, ids[:, None]).squeeze(1))


@pytest.mark.parametrize("top_p", [1.0, 0.95])
def test_sampler_is_stable_under_tiny_logit_noise(top_p):
    """bf16 noise between batch shapes moves logits by ~1e-2. Two near-tied tokens trading
    places must not change what a given uniform draw picks: inverting the CDF in sorted order
    did (the swap moved half the mass), inverting it in vocab order only moves boundaries by
    the noise. Measured on GPU before the fix: 4 of 16 same-seed samples diverged at token 0
    between B=128 and B=4 (bench_smoke_mismatch_20261218T234515Z.json)."""
    from paged_kernel_engine import sample
    # a negligible tail: every boundary after a nudged token moves by the nudge, so a heavy tail
    # of tiny tokens flips draws in proportion to its mass (measured 1.25% with a -4 tail)
    logits = torch.full((50,), -12.0)
    logits[7], logits[30] = 2.0, 2.0 + 1e-3     # near-tie; the nudge swaps their sorted order
    nudged = logits.clone()
    nudged[7] += 2e-3
    n = 4000
    a, _ = sample(logits.expand(n, -1), _fake_reqs(n, 1.0, top_p, seed=11))
    b, _ = sample(nudged.expand(n, -1), _fake_reqs(n, 1.0, top_p, seed=11))
    assert (a != b).float().mean() < 0.01


STORY = "Tell me a very short story about a cat."


def _sampled(seed, extra=(), n=4, cap=12):
    eng = _engine(max_batch_size=8)
    group = eng.submit_group(STORY, n, max_new_tokens=cap, temperature=1.0, seed=seed)
    for p in extra:
        eng.submit(p, max_new_tokens=cap, temperature=1.0, seed=7)
    eng.run()
    return [(r.output_ids, r.logprobs) for r in group]


def test_fixed_seed_reproduces_samples_and_is_batch_independent():
    a = _sampled(seed=123)
    assert _sampled(seed=123) == a
    # same seeds with unrelated requests sharing the batch: same samples (fp32 CPU)
    assert [ids for ids, _ in _sampled(seed=123, extra=["Hi.", "What is 2+2?"])] == [ids for ids, _ in a]
    assert [ids for ids, _ in _sampled(seed=124)] != [ids for ids, _ in a]


def test_group_samples_differ_and_draw_their_own_first_token():
    outs = [ids for ids, _ in _sampled(seed=5, n=8)]
    assert len({tuple(o) for o in outs}) >= 6
    assert len({o[0] for o in outs}) > 1, "siblings reused one first-token draw"


def test_logprobs_match_teacher_forced_recompute():
    """Engine logprobs vs log_softmax(HF logits / T) over prompt+output in one forward, fp32 CPU."""
    from engine import model
    T = 0.8
    eng = _engine()
    reqs = eng.submit_group(STORY, 3, max_new_tokens=10, temperature=T, top_p=0.95, seed=9)
    eng.run()
    worst = 0.0
    for r in reqs:
        ids = torch.tensor([r.prompt_ids + r.output_ids])
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, len(r.prompt_ids) - 1:-1].float()
        ref = torch.log_softmax(logits / T, -1).gather(1, torch.tensor(r.output_ids)[:, None]).squeeze(1)
        worst = max(worst, (ref - torch.tensor(r.logprobs)).abs().max().item())
    # measured 2.4e-5 (fp32 paged decode vs one dense forward); a wrong T or token shift is O(0.1+)
    assert worst < 2e-4, worst
