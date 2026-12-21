"""GRPO core (grpo.py) on a tiny randomly initialized Qwen2: LoRA merge and gradient path,
teacher-forced logprobs, advantages, the clipped loss, and one training step. CPU."""
import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

import grpo


def _toy(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      tie_word_embeddings=True)
    return Qwen2ForCausalLM(cfg).to(dtype).eval()


def _randomize(lora, seed=1, std=0.05):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for b in lora.B:
            b.copy_(torch.randn(b.shape, generator=g) * std)


def test_sync_merges_from_the_base_weights_every_time():
    model = _toy(torch.bfloat16)
    lora = grpo.LoRA(model, engine=None, rank=4, alpha=8)
    w0 = [w.clone() for w in lora.W0]
    _randomize(lora, seed=1)
    lora.sync()
    _randomize(lora, seed=2)
    lora.sync()
    for m, base, a, b in zip(lora.mods, w0, lora.A, lora.B):
        assert torch.equal(m.weight, (base.float() + 2.0 * (b @ a)).to(torch.bfloat16))
    assert not any(p.requires_grad for p in model.parameters())


def test_attached_hooks_leave_the_forward_bit_identical():
    """The hook adds d - d.detach(): the trainer must see exactly the engine's weights."""
    model = _toy(torch.bfloat16)
    lora = grpo.LoRA(model, engine=None, rank=4)
    _randomize(lora)
    lora.sync()
    ids = torch.randint(0, 97, (2, 20), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        plain = model(input_ids=ids).logits
        with lora.attached():
            hooked = model(input_ids=ids).logits
        after = model(input_ids=ids).logits
    assert torch.equal(plain, hooked) and torch.equal(plain, after)


def test_lora_gradient_matches_explicit_merged_weights():
    """Gradient through the hook == gradient of the loss with W = W0 + s B A written out."""
    model = _toy()
    lora = grpo.LoRA(model, engine=None, rank=4, alpha=8)
    _randomize(lora)
    lora.sync()
    ids = torch.randint(0, 97, (2, 12), generator=torch.Generator().manual_seed(3))
    with lora.attached():
        model(input_ids=ids).logits.square().mean().backward()
    hook_grads = [p.grad.clone() for p in lora.params()]

    A = [a.detach().clone().requires_grad_() for a in lora.A]
    B = [b.detach().clone().requires_grad_() for b in lora.B]
    names = {id(m): n for n, m in model.named_modules()}
    weights = {f"{names[id(m)]}.weight": w0 + lora.scale * (b @ a)
               for m, w0, a, b in zip(lora.mods, lora.W0, A, B)}
    torch.func.functional_call(model, weights, (ids,)).logits.square().mean().backward()
    for got, want in zip(hook_grads, [a.grad for a in A] + [b.grad for b in B]):
        assert torch.allclose(got, want, rtol=1e-4, atol=1e-7), (got - want).abs().max()


def test_token_logprobs_match_a_full_forward_per_sequence():
    model = _toy()
    g = torch.Generator().manual_seed(4)
    seqs = [(torch.randint(0, 97, (n,), generator=g).tolist(), torch.randint(0, 97, (k,), generator=g).tolist())
            for n, k in ((5, 3), (9, 6), (2, 1))]
    T = 0.7
    with torch.no_grad():
        got = grpo.token_logprobs(model, seqs, T)
        want = []
        for p, o in seqs:
            logits = model(input_ids=torch.tensor([p + o])).logits[0, len(p) - 1:-1].float() / T
            want.append(logits.log_softmax(-1).gather(1, torch.tensor(o)[:, None]).squeeze(1))
    assert torch.allclose(got, torch.cat(want), atol=1e-5)


def test_group_advantages():
    adv = grpo.group_advantages(torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]]))
    assert torch.allclose(adv[0], torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-3)
    assert torch.equal(adv[1], torch.zeros(4))
    assert adv[2, 3] > 0 > adv[2, 0] and abs(adv[2].sum()) < 1e-5


def test_clipped_loss_values():
    lp = torch.log(torch.tensor([1.5, 1.5, 0.5, 0.5, 1.1]))
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0, 2.0])
    loss = grpo.clipped_pg_loss(lp, torch.zeros(5), adv, clip=0.2)
    # ratio 1.5 with A>0 is clipped to 1.2; with A<0 the unclipped 1.5 is the pessimistic term;
    # ratio 0.5: A>0 keeps 0.5, A<0 takes the clipped 0.8; ratio 1.1 is inside the range
    assert torch.allclose(loss, torch.tensor([-1.2, 1.5, -0.5, 0.8, -2.2]))
    lp.requires_grad_()
    grpo.clipped_pg_loss(lp, torch.zeros(5), adv, clip=0.2).sum().backward()
    assert lp.grad[0] == 0 and lp.grad[3] == 0 and lp.grad[1] != 0


def test_micro_batches_cover_every_sample_once_within_budget():
    samples = [{"prompt_ids": [0] * n, "output_ids": [0] * k, "i": i}
               for i, (n, k) in enumerate([(10, 5), (3, 2), (40, 30), (8, 8), (12, 1)])]
    mbs = list(grpo.micro_batches(samples, max_tokens=40))
    assert sorted(s["i"] for mb in mbs for s in mb) == list(range(5))
    for mb in mbs:
        longest = max(len(s["prompt_ids"]) + len(s["output_ids"]) for s in mb)
        assert len(mb) == 1 or longest * len(mb) <= 40


def test_train_step_moves_logprobs_toward_the_advantage():
    model = _toy()
    lora = grpo.LoRA(model, engine=None, rank=8, alpha=16)
    opt = torch.optim.Adam(lora.params(), lr=1e-2)
    g = torch.Generator().manual_seed(5)
    prompt = torch.randint(0, 97, (6,), generator=g).tolist()
    outs = [torch.randint(0, 97, (5,), generator=g).tolist() for _ in range(2)]
    with torch.no_grad():
        before = [grpo.token_logprobs(model, [(prompt, o)]).sum().item() for o in outs]
        old = [grpo.token_logprobs(model, [(prompt, o)]).tolist() for o in outs]
    samples = [{"prompt_ids": prompt, "output_ids": o, "logprobs": lp, "adv": a}
               for o, lp, a in zip(outs, old, (1.0, -1.0))]
    stats = grpo.train_step(model, lora, opt, samples)
    assert stats["sync_s"] > 0
    with torch.no_grad():
        after = [grpo.token_logprobs(model, [(prompt, o)]).sum().item() for o in outs]
    assert after[0] > before[0] and after[1] < before[1]
    assert stats["mismatch_max_abs"] < 1e-5      # old logprobs came from the same weights
    assert any(b.abs().sum() > 0 for b in lora.B)
