"""
Engine-vs-trainer logprob mismatch for the GRPO rollout engine.

A GRPO trainer recomputes the logprob of every sampled token with a teacher-forced HF forward
and forms the importance ratio exp(trainer_lp - engine_lp). If the engine's logprobs differ
from the trainer's for the same weights, that ratio is biased before any update happens.

This samples a GSM8K group rollout through PagedKernelEngine at temperature 1, recomputes each
sequence's logprobs with the bf16 model as loaded and with an fp32 copy, and reports
delta = engine_lp - trainer_lp. It also reruns a subset at a small batch with the same seeds, to
see how much batch composition alone moves the engine's logprobs.

    modal run bench/modal_run.py --job smoke_mismatch
    modal run bench/modal_run.py --job mismatch
"""
import gc, os, time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUANTILES_ABS = (0.5, 0.9, 0.99, 0.999)
QUANTILES_RATIO = (0.001, 0.01, 0.5, 0.99, 0.999)
CLIP = (0.8, 1.2)   # the usual PPO clip range
POSITION_BUCKETS = ((0, 32), (32, 128), (128, 10 ** 9))


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _peak_mb():
    return torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None


def _blocks_needed(prompt_ids, cap, batch):
    """A pool big enough that `batch` worst-case sequences (no prompt sharing credited) never
    run out, plus the CUDA-graph scratch block, so nothing truncates or waits."""
    from kv_cache import BLOCK_SIZE
    return batch * -(-(max(len(p) for p in prompt_ids) + cap + 1) // BLOCK_SIZE) + 2


def _prompt_ids(prompts):
    from engine import tok
    return [tok(tok.apply_chat_template(p, add_generation_prompt=True, tokenize=False))["input_ids"]
            for p in prompts]


def ranks_from_logits(logits, tokens):
    """Rank of each row's token among that row's logits (0 = top; tied logits share a rank, so
    rank = how many logits are strictly greater) and each row's argmax. Temperature doesn't
    change either."""
    lg = logits.float()
    return (lg > lg.gather(1, tokens[:, None])).sum(-1), lg.argmax(-1)


def rank_flip_stats(engine_rank, engine_top, trainer_rank, trainer_top, tokens):
    """Per sampled token: the engine's and the trainer's rank of it and their argmax. Fractions
    of tokens whose rank differs, whose top-1 differs, and that were the engine's argmax but not
    the trainer's."""
    n = tokens.numel()
    frac = lambda m: m.sum().item() / n
    return {"n": n, "rank_differs": frac(engine_rank != trainer_rank),
            "top1_differs": frac(engine_top != trainer_top),
            "sampled_engine_top1_not_trainer_top1": frac((tokens == engine_top) & (tokens != trainer_top))}


def _rollout(prompts, group_size, B, cap, temperature, top_p, seed):
    """One group per prompt through a fresh engine; returns (reqs in submit order, seconds,
    {req id: (engine rank of each sampled token, engine argmax at each step)}). The ranks are read
    by wrapping the engine's sample() for this measurement only; the wrapper's work is inside the
    timed rollout."""
    import paged_kernel_engine as pke
    PagedKernelEngine = pke.PagedKernelEngine
    seen, real = [], pke.sample

    def spy(logits, reqs):
        ids, lp = real(logits, reqs)
        rank, top = ranks_from_logits(logits, ids)
        seen.append(([r.id for r in reqs], rank, top))
        return ids, lp

    eng = PagedKernelEngine(max_batch_size=B, num_blocks=_blocks_needed(_prompt_ids(prompts), cap, B))
    groups = [eng.submit_group(p, group_size, max_new_tokens=cap, temperature=temperature,
                               top_p=top_p, seed=seed + i) for i, p in enumerate(prompts)]
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    pke.sample = spy            # installed only around run(), so a failure can't leave it patched
    try:
        eng.run()
    finally:
        pke.sample = real
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.perf_counter() - t
    reqs = [r for g in groups for r in g]
    assert all(len(r.logprobs) == len(r.output_ids) > 0 for r in reqs)
    per = {r.id: ([], []) for r in reqs}
    for ids, rank, top in seen:                    # one call per step: rows in the order of ids
        for rid, rk, tp in zip(ids, rank.tolist(), top.tolist()):
            per[rid][0].append(rk)
            per[rid][1].append(tp)
    assert all(len(per[r.id][0]) == len(r.output_ids) for r in reqs)
    del eng
    _free()
    return reqs, dt, per


@torch.no_grad()
def teacher_forced_logprobs(m, seqs, micro_batch):
    """seqs: [(prompt_ids, output_ids)]. Returns per sequence (fp32 CPU logprob, rank, argmax) of
    each output token under the trainer's logits (grpo.token_logits, which the GRPO loss's
    token_logprobs is built on), in length-sorted micro-batches of micro_batch sequences."""
    import grpo
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    out = [None] * len(seqs)
    for s in range(0, len(order), micro_batch):
        idx = order[s:s + micro_batch]
        logits, targets = grpo.token_logits(m, [seqs[i] for i in idx])
        lp = -torch.nn.functional.cross_entropy(logits, targets, reduction="none")
        rank, top = ranks_from_logits(logits, targets)
        sizes = [len(seqs[i][1]) for i in idx]
        for i, a, b, c in zip(idx, lp.cpu().split(sizes), rank.cpu().split(sizes), top.cpu().split(sizes)):
            out[i] = (a, b, c)
        del logits
    return out


def _q(x, qs):
    return {str(q): v for q, v in zip(qs, torch.quantile(x, torch.tensor(qs, dtype=x.dtype)).tolist())}


def _delta_stats(d):
    """d: 1-D float64 tensor of engine_lp - trainer_lp."""
    a, ratio = d.abs(), d.exp()
    return {"n": d.numel(), "mean": d.mean().item(), "mean_abs": a.mean().item(), "max_abs": a.max().item(),
            "abs_quantiles": _q(a, QUANTILES_ABS), "ratio_quantiles": _q(ratio, QUANTILES_RATIO),
            "frac_ratio_outside_clip": ((ratio < CLIP[0]) | (ratio > CLIP[1])).double().mean().item()}


def _slice_stats(d, mask):
    if not mask.any():
        return None
    x = d[mask].abs()
    return {"n": x.numel(), "mean_abs": x.mean().item(), "p99_abs": torch.quantile(x, 0.99).item()}


def mismatch_stats(engine_lp, trainer_lp):
    """engine_lp, trainer_lp: one 1-D tensor per sequence, aligned token for token."""
    delta = [e.double() - t.double() for e, t in zip(engine_lp, trainer_lp)]
    d = torch.cat(delta)
    pos = torch.cat([torch.arange(len(x)) for x in delta])
    seq_sum = torch.stack([x.sum() for x in delta])
    return {
        **_delta_stats(d),
        "by_position": {f"{lo}-{hi - 1}" if hi < 10 ** 9 else f"{lo}+": _slice_stats(d, (pos >= lo) & (pos < hi))
                        for lo, hi in POSITION_BUCKETS},
        "by_source": {"prefill (position 0)": _slice_stats(d, pos == 0), "decode": _slice_stats(d, pos > 0)},
        "per_sequence_sum": {"n": seq_sum.numel(), "mean": seq_sum.mean().item(),
                             "mean_abs": seq_sum.abs().mean().item(), "max_abs": seq_sum.abs().max().item(),
                             "abs_quantiles": _q(seq_sum.abs(), QUANTILES_ABS[:3])},
    }


def batch_composition(reqs, small):
    """Compare each rerun sequence's engine logprobs with the same-seed run in the big batch,
    over the tokens before the first token the two runs disagree on."""
    first_div, diffs = [], []
    for a, b in zip(reqs, small):
        n = next((i for i, (x, y) in enumerate(zip(a.output_ids, b.output_ids)) if x != y), None)
        if n is None and len(a.output_ids) != len(b.output_ids):
            n = min(len(a.output_ids), len(b.output_ids))
        first_div.append(n)
        k = len(a.output_ids) if n is None else n
        diffs.append((torch.tensor(a.logprobs[:k]) - torch.tensor(b.logprobs[:k])).abs().double())
    d = torch.cat(diffs)
    return {"n_sequences": len(reqs), "n_identical": sum(x is None for x in first_div),
            "first_divergence_positions": first_div, "tokens_compared": d.numel(),
            "tokens_total": sum(len(r.output_ids) for r in reqs),
            "mean_abs": d.mean().item() if d.numel() else None, "max_abs": d.max().item() if d.numel() else None,
            "p99_abs": torch.quantile(d, 0.99).item() if d.numel() else None}


def run(n_prompts=64, group_size=8, B=128, cap=256, micro_batch=8, rerun_sequences=16,
        temperature=1.0, top_p=1.0, seed=0):
    import engine as E
    from transformers import AutoModelForCausalLM
    assert group_size <= B and micro_batch >= 1
    import gsm8k
    # the GRPO run's prompts: GSM8K questions under the strict-format system prompt
    prompts = [gsm8k.messages(p["question"]) for p in gsm8k.load("test")[:n_prompts]]
    workload = "gsm8k test + system prompt"
    config = dict(workload=workload, n_prompts=n_prompts, group_size=group_size, max_batch_size=B, max_new_tokens=cap,
                  temperature=temperature, top_p=top_p, seed=seed, micro_batch=micro_batch,
                  rerun_sequences=rerun_sequences, model=E.MODEL, device=E.DEVICE, engine_dtype=str(E.DTYPE))
    peak, timing = {}, {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    reqs, timing["rollout_s"], engine_ranks = _rollout(prompts, group_size, B, cap, temperature, top_p, seed)
    peak["rollout"] = _peak_mb()

    # Same prompts, seeds and group size at a batch just big enough for one group: only the
    # batch composition (who shares the decode step, who shares the prefill forward) changes.
    n_re = -(-rerun_sequences // group_size)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    small, timing["rerun_s"], _ = _rollout(prompts[:n_re], group_size, group_size, cap, temperature, top_p, seed)
    peak["rerun"] = _peak_mb()
    composition = {"big_batch": B, "small_batch": group_size, **batch_composition(reqs[:len(small)], small)}

    seqs = [(r.prompt_ids, r.output_ids) for r in reqs]
    engine_lp = [torch.tensor(r.logprobs, dtype=torch.float32) for r in reqs]
    tokens = {"sequences": len(reqs), "output_tokens": sum(len(o) for _, o in seqs),
              "prompt_tokens": sum(len(p) for p, _ in seqs)}

    trainer = {}

    def recompute(name, m):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        res = teacher_forced_logprobs(m, seqs, micro_batch)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timing[f"recompute_{name}_s"] = time.perf_counter() - t
        peak[f"recompute_{name}"] = _peak_mb()
        lp = [x[0] for x in res]
        flips = rank_flip_stats(torch.cat([torch.tensor(engine_ranks[r.id][0]) for r in reqs]),
                                torch.cat([torch.tensor(engine_ranks[r.id][1]) for r in reqs]),
                                torch.cat([x[1] for x in res]), torch.cat([x[2] for x in res]),
                                torch.cat([torch.tensor(r.output_ids) for r in reqs]))
        trainer[name] = {"dtype": str(next(m.parameters()).dtype), **mismatch_stats(engine_lp, lp),
                         "rank_flips": flips}

    recompute("bf16", E.model)
    if E.DEVICE == "cuda":
        fp32 = AutoModelForCausalLM.from_pretrained(E.MODEL, dtype=torch.float32).to(E.DEVICE).eval()
        recompute("fp32", fp32)
        del fp32
        _free()
    else:
        # CPU runs fp32 already, so the model as loaded is the fp32 trainer.
        recompute("fp32", E.model)
    timing["recompute_s"] = timing["recompute_bf16_s"] + timing["recompute_fp32_s"]
    return {"config": config, "tokens": tokens, "timing": timing, "peak_gpu_mb": peak,
            "trainer": trainer, "batch_composition": composition}
