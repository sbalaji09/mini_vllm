"""
Why does the first answer token's engine-vs-trainer logprob disagree ~4x more than a decode
token's (bench_mismatch_20261218T235435Z.json: 0.048 vs 0.012 mean |delta|)?

The first token comes from an HF prefill forward on both sides; only how prompts are batched
differs. This captures each prompt's first-token log-softmax under:

  A  the engine's own _prefill as rollouts batch it (left-padded, mask, up to 8192 tokens)
  B  the engine prefilling each prompt alone (no padding, batch of 1)
  C  the prompt in a batch of 8 identical copies (batched, no padding)
  P  the prompt alone but left-padded by `pad` tokens, with mask and position_ids (padding, batch of 1)
  D  the trainer's forward: right-padded micro-batches of 8, hidden state at the last prompt position
  E  an fp32 model, prompt alone (reference)

and, from a T=1 group rollout, every token's engine-vs-trainer |delta| with the trainer
distribution's entropy, to see whether token 0 is simply on the same entropy curve as decode.

    modal run bench/modal_run.py --job smoke_first_token
    modal run bench/modal_run.py --job first_token
"""
import gc, time

import torch


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _prompt_ids(n):
    import gsm8k
    from engine import tok
    msgs = [gsm8k.messages(p["question"]) for p in gsm8k.load("test")[:n]]
    return [tok(tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False))["input_ids"] for m in msgs]


@torch.no_grad()
def engine_first_token(prompts, **engine_kw):
    """Each prompt through PagedKernelEngine for one token. Returns ([n, V] fp32 log-softmax of the
    logits the engine drew its first token from, [n] (prefill batch size, left padding))."""
    import paged_kernel_engine as pke
    calls, real = [], pke.sample

    def spy(logits, reqs):
        calls.append((logits.float().log_softmax(-1), reqs))
        return real(logits, reqs)

    pke.sample = spy
    try:
        eng = pke.PagedKernelEngine(**engine_kw)
        reqs = [eng.submit(p, max_new_tokens=1) for p in prompts]
        eng.run()
    finally:
        pke.sample = real
    row, shape = {}, {}
    for lp, rs in calls:              # one call per prefill forward (max_new_tokens=1: no decode)
        longest = max(len(r.prompt_ids) for r in rs)
        for i, r in enumerate(rs):
            row[r.id] = lp[i]
            shape[r.id] = (len(rs), longest - len(r.prompt_ids))
    return torch.stack([row[r.id] for r in reqs]), [shape[r.id] for r in reqs]


@torch.no_grad()
def copies_first_token(m, prompts, k=8):
    dev = next(m.parameters()).device
    return torch.stack([m(input_ids=torch.tensor([p] * k, device=dev), logits_to_keep=1).logits[0, -1]
                        .float().log_softmax(-1) for p in prompts])


@torch.no_grad()
def left_padded_alone(m, prompts, pad):
    dev = next(m.parameters()).device
    out = []
    for p in prompts:
        ids = torch.tensor([[0] * pad + p], device=dev)
        mask = torch.tensor([[0] * pad + [1] * len(p)], device=dev)
        pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
        out.append(m(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1)
                   .logits[0, -1].float().log_softmax(-1))
    return torch.stack(out)


@torch.no_grad()
def trainer_first_token(m, prompts, micro_batch=8):
    """grpo.token_logprobs' forward (right-padded, model.model + lm_head), full distribution at the
    last prompt position. Each prompt carries one output token so sequence shapes match training."""
    dev = next(m.parameters()).device
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for s in range(0, len(order), micro_batch):
        idx = order[s:s + micro_batch]
        L = max(len(prompts[i]) for i in idx) + 1
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        mask = torch.zeros(len(idx), L, dtype=torch.long)
        for r, i in enumerate(idx):
            p = prompts[i]
            ids[r, :len(p) + 1] = torch.tensor(p + [p[-1]])
            mask[r, :len(p) + 1] = 1
        h = m.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
        last = torch.tensor([len(prompts[i]) - 1 for i in idx], device=dev)
        lp = m.lm_head(h[torch.arange(len(idx), device=dev), last]).float().log_softmax(-1)
        for r, i in enumerate(idx):
            out[i] = lp[r]
    return torch.stack(out)


def _q(x, qs=(0.5, 0.9, 0.99)):
    return {str(q): v for q, v in zip(qs, torch.quantile(x.double().cpu(), torch.tensor(qs, dtype=torch.float64)).tolist())}


def compare(x, y, tokens):
    """x, y: [n, V] log-softmax. tokens: [n] one sampled token per prompt (drawn from the
    reference). |delta logp| at that token, at the reference's argmax, and total variation."""
    rows = torch.arange(x.shape[0], device=x.device)
    d_tok = (x[rows, tokens] - y[rows, tokens]).abs()
    top = y.argmax(-1)
    d_top = (x[rows, top] - y[rows, top]).abs()
    tv = 0.5 * (x.exp() - y.exp()).abs().sum(-1)
    return {"sampled_mean_abs": d_tok.mean().item(), "sampled_abs_q": _q(d_tok), "sampled_max_abs": d_tok.max().item(),
            "argmax_mean_abs": d_top.mean().item(), "argmax_max_abs": d_top.max().item(),
            "tv_mean": tv.mean().item(), "tv_max": tv.max().item(), "per_prompt_sampled_abs": d_tok.tolist()}


@torch.no_grad()
def entropy_curve(prompts, group, cap, micro_batch, bins):
    """T=1 group rollout through the default engine; per token: |engine - trainer| logprob,
    the trainer distribution's entropy, and position. Binned by entropy, token 0 vs the rest."""
    import paged_kernel_engine as pke
    from engine import model
    from kv_cache import BLOCK_SIZE
    B = min(128, group * len(prompts))
    eng = pke.PagedKernelEngine(max_batch_size=B, num_blocks=B * -(-(max(map(len, prompts)) + cap) // BLOCK_SIZE) + 2)
    groups = [eng.submit_group(p, group, max_new_tokens=cap, temperature=1.0, seed=i) for i, p in enumerate(prompts)]
    eng.run()
    reqs = [r for g in groups for r in g]
    del eng
    _free()
    delta, ent, pos = [], [], []
    order = sorted(range(len(reqs)), key=lambda i: len(reqs[i].prompt_ids) + len(reqs[i].output_ids))
    dev = next(model.parameters()).device
    for s in range(0, len(order), micro_batch):
        mb = [reqs[i] for i in order[s:s + micro_batch]]
        L = max(len(r.prompt_ids) + len(r.output_ids) for r in mb)
        ids = torch.zeros(len(mb), L, dtype=torch.long)
        mask = torch.zeros(len(mb), L, dtype=torch.long)
        pred = torch.zeros(len(mb), L, dtype=torch.bool)
        for i, r in enumerate(mb):
            p, o = r.prompt_ids, r.output_ids
            ids[i, :len(p) + len(o)] = torch.tensor(p + o)
            mask[i, :len(p) + len(o)] = 1
            pred[i, len(p) - 1:len(p) + len(o) - 1] = True
        h = model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
        lp = model.lm_head(h[pred.to(dev)]).float().log_softmax(-1)
        targets = torch.cat([torch.tensor(r.output_ids) for r in mb]).to(dev)
        trainer = lp.gather(1, targets[:, None]).squeeze(1)
        engine_lp = torch.cat([torch.tensor(r.logprobs) for r in mb]).to(dev)
        delta.append((engine_lp - trainer).abs().cpu())
        ent.append(-(lp.exp() * lp).sum(-1).cpu())
        pos.append(torch.cat([torch.arange(len(r.output_ids)) for r in mb]))
    delta, ent, pos = torch.cat(delta), torch.cat(ent), torch.cat(pos)
    edges = torch.quantile(ent.double(), torch.linspace(0, 1, bins + 1, dtype=torch.float64)).float()
    edges[-1] += 1e-6
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inb = (ent >= lo) & (ent < hi)
        row = {"entropy_lo": lo.item(), "entropy_hi": hi.item()}
        for name, sel in (("token0", inb & (pos == 0)), ("decode", inb & (pos > 0))):
            row[name] = {"n": int(sel.sum()), "mean_abs": delta[sel].mean().item() if sel.any() else None}
        table.append(row)
    return {"tokens": delta.numel(), "sequences": len(reqs),
            "token0": {"mean_abs": delta[pos == 0].mean().item(), "mean_entropy": ent[pos == 0].mean().item()},
            "decode": {"mean_abs": delta[pos > 0].mean().item(), "mean_entropy": ent[pos > 0].mean().item()},
            "by_entropy": table}


@torch.no_grad()   # the fp32 reference model's weights require grad; without this its forwards keep their graphs
def run(n_prompts=128, pad=64, rollout_prompts=64, group=8, cap=256, micro_batch=8, bins=8, seed=0):
    import engine as E
    from transformers import AutoModelForCausalLM
    from kv_cache import BLOCK_SIZE
    t0 = time.perf_counter()
    prompts = _prompt_ids(n_prompts)
    nb = n_prompts * -(-(max(map(len, prompts)) + 1) // BLOCK_SIZE) + 2
    paths, shapes = {}, {}
    paths["A_engine_batched"], shapes["A"] = engine_first_token(
        prompts, max_batch_size=n_prompts, num_blocks=nb, cuda_graphs=False, prefill_batch_tokens=8192, min_admit=4)
    paths["B_engine_alone"], shapes["B"] = engine_first_token(
        prompts, max_batch_size=n_prompts, num_blocks=nb, cuda_graphs=False, prefill_batch_tokens=None, min_admit=1)
    assert all(s == (1, 0) for s in shapes["B"])
    paths["C_batched_no_padding"] = copies_first_token(E.model, prompts)
    paths["P_padded_alone"] = left_padded_alone(E.model, prompts, pad)
    paths["D_trainer"] = trainer_first_token(E.model, prompts, micro_batch)
    if E.DEVICE == "cuda":
        fp32 = AutoModelForCausalLM.from_pretrained(E.MODEL, dtype=torch.float32).to(E.DEVICE).eval()
        paths["E_fp32_alone"] = torch.stack([fp32(input_ids=torch.tensor([p], device=E.DEVICE), logits_to_keep=1)
                                             .logits[0, -1].float().log_softmax(-1) for p in prompts])
        del fp32
        _free()
    else:
        paths["E_fp32_alone"] = paths["B_engine_alone"]   # CPU runs fp32 already
    ref = paths["E_fp32_alone"]
    g = torch.Generator(device=ref.device).manual_seed(seed)
    tokens = torch.multinomial(ref.exp(), 1, generator=g).squeeze(1)
    vs_ref = {k: compare(v, ref, tokens) for k, v in paths.items() if not k.startswith("E")}
    vs_trainer = {k: compare(v, paths["D_trainer"], tokens) for k, v in paths.items() if k[0] in "ABC"}
    # does the batched engine's error grow with the left padding it got?
    a_err = torch.tensor(vs_ref["A_engine_batched"]["per_prompt_sampled_abs"])
    pads = torch.tensor([p for _, p in shapes["A"]])
    by_pad = {}
    for name, sel in (("0", pads == 0), ("1-31", (pads > 0) & (pads < 32)), ("32+", pads >= 32)):
        by_pad[name] = {"n": int(sel.sum()), "mean_abs": a_err[sel].mean().item() if sel.any() else None}
    _free()
    curve = entropy_curve(prompts[:rollout_prompts], group, cap, micro_batch, bins)
    return {"config": dict(n_prompts=n_prompts, pad=pad, rollout_prompts=rollout_prompts, group=group, cap=cap,
                           micro_batch=micro_batch, bins=bins, seed=seed, prompt_tokens=[len(p) for p in prompts]),
            "engine_batched_shapes": [list(s) for s in shapes["A"]],
            "vs_fp32": vs_ref, "vs_trainer": vs_trainer, "engine_batched_error_by_padding": by_pad,
            "entropy_curve": curve, "seconds": time.perf_counter() - t0}
