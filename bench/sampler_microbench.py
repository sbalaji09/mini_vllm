"""
The sampler's greedy path, before and after the K4 kernel (paged_attention.argmax_logprob).

    modal run bench/modal_run.py --job sampler_microbench

Rows of bf16 logits over the model's 151,936-token vocabulary, R = 1, 32, 128. Baseline is the
sampler's greedy path as it was: an fp32 copy of the logits divided by a per-row temperature
tensor built from a Python list, log_softmax over [R, vocab], argmax, gather. Also records the
kernel's error against that fp32 reference, which is where the GPU test's tolerance comes from.
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch

VOCAB = 151936


def old_greedy(logits):
    temps = torch.tensor([1.0] * logits.shape[0], device=logits.device)
    logp = torch.log_softmax(logits.float() / temps[:, None], dim=-1)
    ids = logits.argmax(-1)
    return ids, logp.gather(1, ids[:, None]).squeeze(1)


def run():
    from kernel_microbench import _time_ms
    from paged_attention import argmax_logprob
    g = torch.Generator(device="cuda").manual_seed(0)
    results = {}
    for R in (1, 32, 128):
        # std 4 puts the top logit near 20, about where the model's are; bf16 makes ties common
        logits = (torch.randn(R, VOCAB, device="cuda", generator=g) * 4).to(torch.bfloat16)
        ref_ids, ref_lp = old_greedy(logits)
        ids, lp = argmax_logprob(logits)
        err = (lp - ref_lp).abs()
        results[str(R)] = {
            "old_ms": _time_ms(lambda: old_greedy(logits)),
            "kernel_ms": _time_ms(lambda: argmax_logprob(logits)),
            "ids_equal": bool((ids == ref_ids).all().item()),
            "lp_max_abs_err": err.max().item(), "lp_mean_abs_err": err.mean().item(),
            "lp_max_rel_err": (err / ref_lp.abs().clamp_min(1e-30)).max().item(),
            "rows_with_tied_max": int(((logits == logits.max(-1, keepdim=True).values).sum(-1) > 1).sum().item()),
        }
        r = results[str(R)]
        r["speedup"] = r["old_ms"]["median_ms"] / r["kernel_ms"]["median_ms"]
    return {"config": {"vocab": VOCAB, "dtype": "bfloat16", "logit_std": 4.0, "seed": 0}, "results": results}
