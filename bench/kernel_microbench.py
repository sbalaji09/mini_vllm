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
            "results": results, "k3_vs_k5": k3_vs_k5()}


def _decode_batch(R, lens, hkv=2, d=128, blk=16, seed=0):
    """bf16 pool with each row's blocks shuffled across it, as the engine's pool is after a run."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    nb = [math.ceil(n / blk) for n in lens]
    num_blocks = sum(nb) + 8
    perm = torch.randperm(num_blocks, device="cuda", generator=g).to(torch.int32)
    bt = torch.zeros(R, max(nb), dtype=torch.int32, device="cuda")
    cur = 0
    for r, n in enumerate(nb):
        bt[r, :n] = perm[cur:cur + n]
        cur += n
    k_pool = torch.randn(num_blocks, hkv, blk, d, device="cuda", generator=g).bfloat16()
    v_pool = torch.randn(num_blocks, hkv, blk, d, device="cuda", generator=g).bfloat16()
    q = torch.randn(R, 12, d, device="cuda", generator=g).bfloat16()
    return q, k_pool, v_pool, bt, seq_lens


def k3_vs_k5():
    """K3 and K5 at the engine's decode shapes, bf16. "profile" lengths are uniform in 100-200
    tokens, around the mean context of the graphed-step profile (143 at B=32, 157 at B=128).
    Each case also reports the K/V bytes it must read and the time that takes at the L4's
    300 GB/s, the floor any kernel is measured against."""
    from paged_attention import paged_decode_batched, paged_decode_gqa
    out = {}
    for R in (32, 128):
        g = torch.Generator().manual_seed(R)
        for label, lens in (("profile", torch.randint(100, 201, (R,), generator=g).tolist()),
                            ("512", [512] * R), ("2048", [2048] * R)):
            q, kp, vp, bt, sl = _decode_batch(R, lens)
            kv_bytes = sum(lens) * 2 * 2 * 128 * 2   # K and V, 2 KV heads, head_dim 128, bf16
            case = {"kv_mb_per_layer": round(kv_bytes / 1e6, 3),
                    "floor_ms_per_layer_at_300GBps": round(kv_bytes / 300e9 * 1e3, 4),
                    "k3": _time_ms(lambda: paged_decode_batched(q, kp, vp, bt, sl, 2, 128 ** -0.5))}
            for t in (1, 2, 4, 8):
                for f32 in (True, False):
                    case[f"k5_tile{t}_{'fp32' if f32 else 'bf16'}_dot"] = _time_ms(
                        lambda t=t, f32=f32: paged_decode_gqa(q, kp, vp, bt, sl, 2, 128 ** -0.5, tile_blocks=t, fp32_dot=f32))
            out[f"R{R}_{label}"] = case
    return out
