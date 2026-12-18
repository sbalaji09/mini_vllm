"""
Re-measure the README's kernel microbenchmark and put it next to a fairer baseline.

    modal run bench/modal_run.py --job microbench

Same setup as paged_attention.bench_kernel_vs_gather (R=64, 12 q-heads, 2 kv-heads,
head_dim 128, lengths up to 512, seed 1), timed 5 times x 50 iterations, in fp32 (the
original) and bf16 (what the engine runs). Baselines:
  gather_attend   the original: per-sequence Python loop gathering blocks, then attention.
  sdpa_*          attention alone over an already-contiguous cache (no gather at all), i.e.
                  roughly what a contiguous-cache engine pays for attention each step. Two
                  variants: enable_gqa=True, and KV heads pre-expanded to 12 outside the timed
                  region (HF's repeat_kv layout). The faster one is the fair baseline.
"""
import math, os, statistics, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch


def _time_ms(fn, iters=50, reps=5):
    for _ in range(5):
        fn()
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t) / iters * 1e3)
    return {"median_ms": statistics.median(out), "min_ms": min(out), "max_ms": max(out),
            "reps": reps, "iters_per_rep": iters}


def run():
    from paged_attention import _build_batch, gather_attend, paged_decode_batched
    R, hq, hkv, d, max_len = 64, 12, 2, 128, 512
    scale = d ** -0.5
    results = {}
    for dtype in (torch.float32, torch.bfloat16):
        k_pool, v_pool, bt, seq_lens = _build_batch(R, hkv, d, max_len=max_len, seed=1)
        k_pool, v_pool = k_pool.to(dtype), v_pool.to(dtype)
        q = torch.randn(R, hq, d, device="cuda", dtype=dtype)
        # Contiguous left-aligned cache with a padding mask, built once outside the timed region.
        K = torch.zeros(R, hkv, max_len, d, device="cuda", dtype=dtype)
        V = torch.zeros_like(K)
        for r in range(R):
            L = int(seq_lens[r])
            ids = bt[r, :math.ceil(L / 16)].long()
            K[r, :, :L] = k_pool[ids].permute(1, 0, 2, 3).reshape(hkv, -1, d)[:, :L]
            V[r, :, :L] = v_pool[ids].permute(1, 0, 2, 3).reshape(hkv, -1, d)[:, :L]
        mask = (torch.arange(max_len, device="cuda")[None, :] < seq_lens[:, None])[:, None, None, :]
        Kx, Vx = K.repeat_interleave(hq // hkv, 1), V.repeat_interleave(hq // hkv, 1)
        sdpa_gqa = lambda: torch.nn.functional.scaled_dot_product_attention(
            q[:, :, None, :], K, V, attn_mask=mask, scale=scale, enable_gqa=True)
        sdpa_expanded = lambda: torch.nn.functional.scaled_dot_product_attention(
            q[:, :, None, :], Kx, Vx, attn_mask=mask, scale=scale)
        t_kernel = _time_ms(lambda: paged_decode_batched(q, k_pool, v_pool, bt, seq_lens, hkv, scale))
        t_gather = _time_ms(lambda: gather_attend(q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len))
        t_gqa, t_exp = _time_ms(sdpa_gqa), _time_ms(sdpa_expanded)
        best = min(t_gqa["median_ms"], t_exp["median_ms"])
        results[str(dtype).replace("torch.", "")] = {
            "kernel": t_kernel, "gather_attend": t_gather,
            "sdpa_contiguous_enable_gqa": t_gqa, "sdpa_contiguous_kv_expanded": t_exp,
            "speedup_vs_gather_attend": t_gather["median_ms"] / t_kernel["median_ms"],
            "speedup_vs_best_sdpa_contiguous": best / t_kernel["median_ms"],
        }
    return {"config": {"R": R, "n_q_heads": hq, "n_kv_heads": hkv, "head_dim": d,
                       "max_len": max_len, "seq_len_seed": 1, "block_size": 16},
            "results": results}
