"""
GRPO on GSM8K with paged_kernel_engine as the rollout engine, on one GPU.

One step: the engine samples `group` answers per prompt, each answer is scored (gsm8k.reward),
advantages are normalized within each prompt's group, and one optimizer step is taken on a
token-level clipped policy-gradient loss. The policy is the engine's model plus LoRA.

Weight sharing. The engine's CUDA graphs captured the model's weight tensors by address, so the
policy's weights must change in place. LoRA.sync() writes bf16(W0 + scale * B @ A) into each
target weight after every optimizer step: the engine then samples from the updated policy. In
the trainer's forward a hook adds d - d.detach() with d = scale * x A^T B^T: exactly zero in
value (the merged weight already holds the update), and d's gradient in backward. The trainer
therefore computes logprobs with the very weights the engine sampled with, and nothing replaces
a module or a parameter tensor.
"""
import contextlib, math, time

import torch

TARGETS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


class LoRA:
    def __init__(self, model, *, engine, rank=32, alpha=32, seed=0):
        """engine: the PagedKernelEngine that samples with these weights; every in-place weight
        write refuses while it has requests in flight. Required, so a caller can't drop it by
        accident: pass None only when no engine shares the weights."""
        self.scale = alpha / rank
        self.engine = engine
        model.requires_grad_(False)   # only A and B train; base weights change only through sync()
        self.mods =[layer.get_submodule(t) for layer in model.model.layers for t in TARGETS]
        dev = self.mods[0].weight.device
        g = torch.Generator().manual_seed(seed)
        # B = 0: the policy starts as the base model. A, B in fp32; only they get gradients.
        self.A = [(torch.randn(rank, m.in_features, generator=g) / math.sqrt(m.in_features))
                  .to(dev).requires_grad_() for m in self.mods]
        self.B = [torch.zeros(m.out_features, rank, device=dev, requires_grad=True) for m in self.mods]
        # Merging from W0 every time, rather than adding each step's delta to the bf16 weight,
        # keeps updates smaller than a bf16 ulp of W from rounding away.
        self.W0 = [m.weight.detach().clone() for m in self.mods]

    def params(self):
        return self.A + self.B

    def _require_idle_engine(self):
        # A sequence in flight would continue on K/V computed with the old weights.
        e = self.engine
        if e is not None and (e.waiting or e.running or e.pending):
            raise RuntimeError(f"weight write with {len(e.waiting) + len(e.pending)} waiting and {len(e.running)} running "
                               "requests in flight; finish them (engine.run()) first")

    @torch.no_grad()
    def sync(self):
        self._require_idle_engine()
        for m, w0, a, b in zip(self.mods, self.W0, self.A, self.B):
            m.weight.copy_((w0.float() + self.scale * (b @ a)).to(m.weight.dtype))

    @torch.no_grad()
    def restore(self):
        """Put the base weights back (the model is a module global shared with the engine)."""
        self._require_idle_engine()
        for m, w0 in zip(self.mods, self.W0):
            m.weight.copy_(w0)

    @contextlib.contextmanager
    def attached(self):
        """Gradient path for A and B in the trainer's forward. Not attached while the engine runs."""
        def hook(a, b):
            def f(mod, inp, out):
                # x detached: the gradient into x already flows through the merged weight,
                # which holds scale * B @ A; letting it flow through d too would count it twice
                d = self.scale * ((inp[0].detach().float() @ a.T) @ b.T)
                return out + (d - d.detach()).to(out.dtype)
            return f
        handles = [m.register_forward_hook(hook(a, b)) for m, a, b in zip(self.mods, self.A, self.B)]
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    def state(self):
        return {"A": [a.detach().cpu() for a in self.A], "B": [b.detach().cpu() for b in self.B]}

    @torch.no_grad()
    def load(self, state):
        self._require_idle_engine()   # before touching A and B, so a refused load changes nothing
        for p, s in zip(self.A + self.B, state["A"] + state["B"]):
            p.copy_(s)
        self.sync()


def group_advantages(rewards):
    """rewards [G, n] -> (r - group mean) / (group std + eps). A group whose samples all got the
    same reward has zero advantage everywhere and contributes no gradient."""
    return (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, keepdim=True, unbiased=False) + 1e-4)


def token_logits(model, seqs, temperature=1.0):
    """seqs: list of (prompt_ids, output_ids). One forward over prompt+output, right-padded;
    returns (fp32 logits / T at each position whose next token is an output token [tokens, vocab],
    the output tokens [tokens]), concatenated in seqs order. The vocab projection runs only at
    output positions, so full-vocab logits exist for this micro-batch's output tokens alone."""
    dev = next(model.parameters()).device
    L = max(len(p) + len(o) for p, o in seqs)
    ids = torch.zeros(len(seqs), L, dtype=torch.long)
    mask = torch.zeros(len(seqs), L, dtype=torch.long)
    pred = torch.zeros(len(seqs), L, dtype=torch.bool)   # positions whose next token is an output token
    for i, (p, o) in enumerate(seqs):
        ids[i, :len(p) + len(o)] = torch.tensor(p + o)
        mask[i, :len(p) + len(o)] = 1
        pred[i, len(p) - 1:len(p) + len(o) - 1] = True
    ids, mask, pred = ids.to(dev), mask.to(dev), pred.to(dev)
    h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    logits = model.lm_head(h[pred]).float() / temperature
    return logits, torch.cat([torch.tensor(o) for _, o in seqs]).to(dev)


def token_logprobs(model, seqs, temperature=1.0):
    """fp32 log_softmax(logits / T) at each output token of seqs, concatenated (see token_logits)."""
    logits, targets = token_logits(model, seqs, temperature)
    # fused: autograd keeps the fp32 logits only, not a second [tokens, vocab] log_softmax
    return -torch.nn.functional.cross_entropy(logits, targets, reduction="none")


def clipped_pg_loss(lp, old_lp, adv, clip=0.2):
    """Per-token PPO-clipped policy-gradient loss. old_lp: the behaviour policy's logprobs (the
    engine's, from sampling), so the ratio also absorbs any engine-vs-trainer mismatch."""
    ratio = (lp - old_lp).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)


def micro_batches(samples, max_tokens):
    """Greedy packing by padded length (sorted, so padding stays small)."""
    batch, longest = [], 0
    for s in sorted(samples, key=lambda s: len(s["prompt_ids"]) + len(s["output_ids"])):
        n = len(s["prompt_ids"]) + len(s["output_ids"])
        if batch and max(longest, n) * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest = [], 0
        batch.append(s)
        longest = max(longest, n)
    if batch:
        yield batch


def train_step(model, lora, opt, samples, temperature=1.0, clip=0.2, max_tokens=4096, max_grad_norm=1.0):
    """One optimizer step on samples (dicts with prompt_ids, output_ids, logprobs, adv). The loss
    is summed over every output token and divided by their total count (token-level). Weights
    don't change until opt.step(), so the trainer's logprobs here are the same policy the engine
    sampled from: lp - old_lp is the engine-vs-trainer mismatch, logged per step for free."""
    samples = [s for s in samples if s["adv"] != 0.0]
    stats = {"trained_samples": len(samples)}
    if not samples:
        return stats
    total = sum(len(s["output_ids"]) for s in samples)
    deltas, clipped, loss_sum = [], 0, 0.0
    model.train()
    with lora.attached():
        for mb in micro_batches(samples, max_tokens):
            lp = token_logprobs(model, [(s["prompt_ids"], s["output_ids"]) for s in mb], temperature)
            dev = lp.device
            old = torch.cat([torch.tensor(s["logprobs"]) for s in mb]).to(dev)
            adv = torch.cat([torch.full((len(s["output_ids"]),), s["adv"]) for s in mb]).to(dev)
            loss = clipped_pg_loss(lp, old, adv, clip).sum() / total
            loss.backward()
            with torch.no_grad():
                deltas.append(lp - old)
                clipped += int(((lp - old).exp() - 1).abs().gt(clip).sum())
                loss_sum += loss.item()
    model.eval()
    grad_norm = torch.nn.utils.clip_grad_norm_(lora.params(), max_grad_norm).item()
    opt.step()
    opt.zero_grad(set_to_none=True)
    # synchronize around it: sync() only queues GPU work, so without this it times the launches
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    lora.sync()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sync_s = time.perf_counter() - t
    d = torch.cat(deltas)
    stats.update(sync_s=sync_s, loss=loss_sum, grad_norm=grad_norm, tokens=total, clip_frac=clipped / total,
                 mismatch_mean_abs=d.abs().mean().item(), mismatch_max_abs=d.abs().max().item(),
                 ratio_min=d.exp().min().item(), ratio_max=d.exp().max().item())
    return stats
