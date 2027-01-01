"""Triton kernel correctness: K0-K3 (fp32, same seeds/shapes/tolerances as paged_attention.py's
own checks, now recording the measured error) and a bf16 test of the batched K3 kernel."""
import math

import pytest
import torch

pytestmark = pytest.mark.gpu


def _err(got, ref):
    d = (got.float() - ref.float()).abs()
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item(),
            "max_abs_over_max_ref": d.max().item() / ref.float().abs().max().item()}


def test_k0_softmax(measure):
    from paged_attention import triton_softmax
    torch.manual_seed(0)
    x = torch.randn(128, 500, device="cuda", dtype=torch.float32)
    ref, got = torch.softmax(x, dim=-1), triton_softmax(x)
    measure.update(_err(got, ref), dtype="float32", atol=1e-5)
    assert torch.allclose(got, ref, atol=1e-5)


def test_k1_flash_decode(measure):
    from paged_attention import flash_decode
    torch.manual_seed(0)
    seq_len, d = 200, 128
    q = torch.randn(d, device="cuda")
    k = torch.randn(seq_len, d, device="cuda")
    v = torch.randn(seq_len, d, device="cuda")
    scale = d ** -0.5
    ref = torch.softmax((k @ q) * scale, dim=0) @ v
    got = flash_decode(q, k, v, scale)
    measure.update(_err(got, ref), dtype="float32", atol=1e-3)
    assert torch.allclose(got, ref, atol=1e-3)


def test_k2_paged_decode(measure):
    from paged_attention import paged_decode
    torch.manual_seed(0)
    seq_len, d, blk = 200, 128, 16
    n_seq_blocks = math.ceil(seq_len / blk)
    num_blocks = n_seq_blocks + 5
    scale = d ** -0.5
    q = torch.randn(d, device="cuda")
    k = torch.randn(seq_len, d, device="cuda")
    v = torch.randn(seq_len, d, device="cuda")
    k_pool = torch.zeros(num_blocks, 1, blk, d, device="cuda")
    v_pool = torch.zeros_like(k_pool)
    phys = torch.randperm(num_blocks, device="cuda")[:n_seq_blocks].to(torch.int32)
    for t in range(seq_len):
        k_pool[phys[t // blk], 0, t % blk] = k[t]
        v_pool[phys[t // blk], 0, t % blk] = v[t]
    ref = torch.softmax((k @ q) * scale, dim=0) @ v
    got = paged_decode(q, k_pool, v_pool, phys, seq_len, kv_head=0, scale=scale)
    measure.update(_err(got, ref), dtype="float32", atol=1e-3)
    assert torch.allclose(got, ref, atol=1e-3)


def test_k3_batched_gqa_fp32(measure):
    from paged_attention import _build_batch, gather_attend, paged_decode_batched
    torch.manual_seed(0)
    R, hq, hkv, d, max_len = 8, 12, 2, 128, 300
    scale = d ** -0.5
    k_pool, v_pool, bt, seq_lens = _build_batch(R, hkv, d, max_len=max_len)
    q = torch.randn(R, hq, d, device="cuda")
    ref = gather_attend(q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len)
    got = paged_decode_batched(q, k_pool, v_pool, bt, seq_lens, hkv, scale)
    measure.update(_err(got, ref), dtype="float32", atol=1e-3)
    assert torch.allclose(got, ref, atol=1e-3)


# Qwen2.5-1.5B attention shape: 12 query heads share 2 KV heads (group 6), head_dim 128.
# Lengths hit the block-boundary cases (1, 15/16/17, 255/256/257) and long sequences.
BF16_SEQ_LENS = [1, 2, 15, 16, 17, 31, 64, 100, 255, 256, 257, 511, 1000, 1024, 1500, 2048]


def _bf16_case(seed=0):
    R, hq, hkv, d, blk = len(BF16_SEQ_LENS), 12, 2, 128, 16
    g = torch.Generator(device="cuda").manual_seed(seed)
    seq_lens = torch.tensor(BF16_SEQ_LENS, dtype=torch.int32, device="cuda")
    max_len = max(BF16_SEQ_LENS)
    nb = [math.ceil(n / blk) for n in BF16_SEQ_LENS]
    num_blocks = sum(nb) + 32
    # Shuffled, non-overlapping physical blocks per sequence: no sequence is contiguous.
    perm = torch.randperm(num_blocks, device="cuda", generator=g).to(torch.int32)
    bt = torch.zeros(R, math.ceil(max_len / blk), dtype=torch.int32, device="cuda")
    cur = 0
    for r, n in enumerate(nb):
        bt[r, :n] = perm[cur:cur + n]
        cur += n
    k_pool = torch.randn(num_blocks, hkv, blk, d, device="cuda", generator=g).bfloat16()
    v_pool = torch.randn(num_blocks, hkv, blk, d, device="cuda", generator=g).bfloat16()
    q = torch.randn(R, hq, d, device="cuda", generator=g).bfloat16()
    return q, k_pool, v_pool, bt, seq_lens, hkv, d ** -0.5, max_len


def _sdpa_bf16(q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len):
    """What plain PyTorch gives in bf16 on the same inputs: gather, then SDPA with a mask."""
    R, hq, d = q.shape
    blk = k_pool.shape[2]
    K = torch.zeros(R, hkv, max_len, d, device="cuda", dtype=q.dtype)
    V = torch.zeros_like(K)
    for r in range(R):
        L = int(seq_lens[r])
        ids = bt[r, :math.ceil(L / blk)].long()
        K[r, :, :L] = k_pool[ids].permute(1, 0, 2, 3).reshape(hkv, -1, d)[:, :L]
        V[r, :, :L] = v_pool[ids].permute(1, 0, 2, 3).reshape(hkv, -1, d)[:, :L]
    K, V = K.repeat_interleave(hq // hkv, 1), V.repeat_interleave(hq // hkv, 1)
    mask = (torch.arange(max_len, device="cuda")[None, :] < seq_lens[:, None])[:, None, None, :]
    out = torch.nn.functional.scaled_dot_product_attention(q[:, :, None, :], K, V,
                                                           attn_mask=mask, scale=scale)
    return out[:, :, 0, :]


def test_k3_bf16_vs_fp32_reference(measure):
    from paged_attention import gather_attend, paged_decode_batched
    q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len = _bf16_case()
    # fp32 math on the same bf16-rounded inputs isolates the kernel's arithmetic error
    # from input quantization, which both sides share.
    ref = gather_attend(q.float(), k_pool.float(), v_pool.float(), bt, seq_lens, hkv, scale, max_len)
    got = paged_decode_batched(q, k_pool, v_pool, bt, seq_lens, hkv, scale)
    sdpa = _sdpa_bf16(q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len)
    kernel_err, sdpa_err = _err(got, ref), _err(sdpa, ref)
    rel = ((got.float() - ref).abs() / ref.abs().clamp_min(1e-3)).max().item()
    per_len = {int(n): (got[r].float() - ref[r]).abs().max().item()
               for r, n in enumerate(BF16_SEQ_LENS)}
    measure.update(kernel=kernel_err, sdpa_bf16=sdpa_err, kernel_max_elementwise_rel=rel,
                   kernel_max_abs_by_seq_len=per_len, output_dtype=str(got.dtype),
                   shape={"R": len(BF16_SEQ_LENS), "n_q_heads": 12, "n_kv_heads": 2, "head_dim": 128})
    assert got.dtype == torch.bfloat16
    assert torch.isfinite(got.float()).all()
    assert rel <= BF16_MAX_ELEMENTWISE_REL
    assert kernel_err["max_abs"] <= BF16_VS_SDPA_FACTOR * sdpa_err["max_abs"]


# Set from bench/results/bench_tests_20261218T010132Z.json (measurement pass, L4):
# kernel max elementwise rel error 0.00387 = 2**-8, i.e. one bf16 ulp. The kernel accumulates
# in fp32 and rounds its output to bf16, so one ulp is the floor; two ulps leaves room for
# the fp32 summation-order difference without hiding a real bug (a wrong block or head
# would show up as O(1) error). Kernel max abs error was 0.89x that of plain bf16 SDPA on the
# same inputs; the kernel must stay within 1.25x of what PyTorch's own bf16 path gives.
BF16_MAX_ELEMENTWISE_REL = 2 ** -7
BF16_VS_SDPA_FACTOR = 1.25


def test_k3_bf16_tolerance_catches_a_wrong_block(measure):
    """Negative control: with one block-table entry pointing at the wrong physical block, the
    same comparison must blow through the tolerance, or the tolerance proves nothing."""
    from paged_attention import gather_attend, paged_decode_batched
    q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len = _bf16_case()
    ref = gather_attend(q.float(), k_pool.float(), v_pool.float(), bt, seq_lens, hkv, scale, max_len)
    bad = bt.clone()
    r = BF16_SEQ_LENS.index(100)
    bad[r, 0] = bt[r + 1, 0]  # sequence r reads another sequence's first block
    got = paged_decode_batched(q, k_pool, v_pool, bad, seq_lens, hkv, scale)
    rel = ((got.float() - ref).abs() / ref.abs().clamp_min(1e-3)).max().item()
    measure.update(max_elementwise_rel_with_wrong_block=rel)
    assert rel > BF16_MAX_ELEMENTWISE_REL


# K5: K3's contract, one program per (sequence, KV head). Same inputs as K3; tiles of 1, 2 and 4
# blocks (16, 32, 64 tokens) put BF16_SEQ_LENS on both sides of tile edges.
TILES = [1, 2, 4]


@pytest.mark.parametrize("tile_blocks", TILES)
def test_k5_gqa_fp32(tile_blocks, measure):
    from paged_attention import _build_batch, gather_attend, paged_decode_gqa
    torch.manual_seed(0)
    R, hq, hkv, d, max_len = 8, 12, 2, 128, 300
    scale = d ** -0.5
    k_pool, v_pool, bt, seq_lens = _build_batch(R, hkv, d, max_len=max_len)
    q = torch.randn(R, hq, d, device="cuda")
    ref = gather_attend(q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len)
    got = paged_decode_gqa(q, k_pool, v_pool, bt, seq_lens, hkv, scale, tile_blocks=tile_blocks)
    measure.update(_err(got, ref), dtype="float32", atol=1e-3)
    assert torch.allclose(got, ref, atol=1e-3)


# K5 in bf16 rounds p to bf16 before P @ V (tensor-core dots), so K3's one-ulp elementwise bound,
# set for a kernel that keeps every product in fp32, does not apply. Its reference is PyTorch's
# own bf16 SDPA on the same inputs: bench_tests_20261224T064438Z.json measured max abs 0.00826 vs
# SDPA's 0.00826, mean abs 2.80e-4 vs 2.82e-4, max elementwise rel 1.31 (where outputs sit near
# 0). Each must stay within K3's BF16_VS_SDPA_FACTOR of SDPA's; a wrong block is off by O(1).
@pytest.mark.parametrize("tile_blocks", TILES)
def test_k5_bf16_vs_fp32_reference(tile_blocks, measure):
    from paged_attention import gather_attend, paged_decode_batched, paged_decode_gqa
    q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len = _bf16_case()
    ref = gather_attend(q.float(), k_pool.float(), v_pool.float(), bt, seq_lens, hkv, scale, max_len)
    got = paged_decode_gqa(q, k_pool, v_pool, bt, seq_lens, hkv, scale, tile_blocks=tile_blocks)
    k3 = paged_decode_batched(q, k_pool, v_pool, bt, seq_lens, hkv, scale)
    sdpa = _sdpa_bf16(q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len)
    kernel_err, sdpa_err = _err(got, ref), _err(sdpa, ref)
    rel = lambda x: ((x.float() - ref).abs() / ref.abs().clamp_min(1e-3)).max().item()
    measure.update(kernel=kernel_err, sdpa_bf16=sdpa_err, kernel_max_elementwise_rel=rel(got),
                   sdpa_max_elementwise_rel=rel(sdpa), vs_k3=_err(got, k3), output_dtype=str(got.dtype))
    assert got.dtype == torch.bfloat16
    assert torch.isfinite(got.float()).all()
    for key in ("max_abs", "mean_abs"):
        assert kernel_err[key] <= BF16_VS_SDPA_FACTOR * sdpa_err[key], key
    assert rel(got) <= BF16_VS_SDPA_FACTOR * rel(sdpa)


@pytest.mark.parametrize("kernel", ["k3", "k5"])
def test_real_rows_ignore_table_width_and_padding_rows(kernel, measure):
    """What the CUDA graphs rely on: a padded batch (wider block table, extra rows reading only a
    scratch block) must leave the real rows' outputs alone. Same 6 rows three ways: (a) the eager
    layout, block table as wide as the longest row; (b) the table widened to the graphs' 128
    columns; (c) b plus 2 padding rows of length 1 on a scratch block. a == b == c bit for bit, or
    a row's output depends on something outside it. b != a alone would mean a different compiled
    specialization for the stride (fp32 ordering), not cross-row leakage."""
    from paged_attention import paged_decode_batched, paged_decode_gqa
    attn = {"k3": paged_decode_batched, "k5": paged_decode_gqa}[kernel]
    q, k_pool, v_pool, bt, seq_lens, hkv, scale, _ = _bf16_case()
    rows = [BF16_SEQ_LENS.index(n) for n in (17, 64, 100, 255, 257, 1000)]
    q6, sl6 = q[rows], seq_lens[rows]
    width = int((sl6.max() + 15) // 16)
    bt6 = bt[rows, :width].contiguous()
    wide = torch.zeros(6, 128, dtype=torch.int32, device="cuda")
    wide[:, :width] = bt6
    used = {int(b) for r, n in enumerate(BF16_SEQ_LENS) for b in bt[r, :(n + 15) // 16]}
    scratch = min(set(range(k_pool.shape[0])) - used)   # _bf16_case leaves 32 blocks unused
    pad_bt = torch.cat([wide, torch.full((2, 128), scratch, dtype=torch.int32, device="cuda")])
    pad_q = torch.cat([q6, torch.randn(2, *q6.shape[1:], device="cuda").to(q6.dtype)])
    pad_sl = torch.cat([sl6, torch.ones(2, dtype=torch.int32, device="cuda")])
    a = attn(q6, k_pool, v_pool, bt6, sl6, hkv, scale)
    b = attn(q6, k_pool, v_pool, wide, sl6, hkv, scale)
    c = attn(pad_q, k_pool, v_pool, pad_bt, pad_sl, hkv, scale)[:6]
    measure.update(eager_width=width, a_eq_b=bool(torch.equal(a, b)), b_eq_c=bool(torch.equal(b, c)),
                   max_abs_a_b=(a.float() - b.float()).abs().max().item(),
                   max_abs_b_c=(b.float() - c.float()).abs().max().item())
    assert torch.equal(b, c), "a real row's output depends on padding rows"
    assert torch.equal(a, b), "a real row's output depends on the block table's width"


def test_k5_bf16_tolerance_catches_a_wrong_block(measure):
    """K3's negative control, through K5 and K5's bound."""
    from paged_attention import gather_attend, paged_decode_gqa
    q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len = _bf16_case()
    ref = gather_attend(q.float(), k_pool.float(), v_pool.float(), bt, seq_lens, hkv, scale, max_len)
    sdpa_err = _err(_sdpa_bf16(q, k_pool, v_pool, bt, seq_lens, hkv, scale, max_len), ref)
    bad = bt.clone()
    r = BF16_SEQ_LENS.index(100)
    bad[r, 0] = bt[r + 1, 0]
    err = _err(paged_decode_gqa(q, k_pool, v_pool, bad, seq_lens, hkv, scale), ref)
    measure.update(max_abs_with_wrong_block=err["max_abs"], sdpa_max_abs=sdpa_err["max_abs"])
    assert err["max_abs"] > BF16_VS_SDPA_FACTOR * sdpa_err["max_abs"]


# K4: argmax + logprob per row. Against fp32 log_softmax over bf16 logits (151,936 columns, std
# 4) the max |logprob error| measured 4.8e-7 (bench_sampler_microbench_20261222T185143Z.json)
# and 5.7e-7 on this test's rows (bench_tests_20261222T080836Z.json): a few fp32 ulps from
# summing the row in 4096-wide chunks instead of torch's order. The bound is 3.5x the larger;
# a dropped rescale or a wrong max is off by orders of magnitude more.
K4_LOGPROB_ATOL = 2e-6


def test_k4_argmax_logprob(measure):
    from paged_attention import argmax_logprob
    g = torch.Generator(device="cuda").manual_seed(0)
    logits = (torch.randn(129, 151936, device="cuda", generator=g) * 4).to(torch.bfloat16)
    # tied maxima: across chunk boundaries (chunks are 4096 wide), adjacent within one chunk
    ties = {0: (5, 4100, 150000), 1: (8191, 8192), 2: (100, 101)}
    for row, cols in ties.items():
        logits[row, list(cols)] = 40.0
    logits[3, :2 * 4096 + 7] = float("-inf")   # a masked prefix longer than the first chunks
    ref_ids = logits.argmax(-1)
    ref_lp = torch.log_softmax(logits.float(), dim=-1).gather(1, ref_ids[:, None]).squeeze(1)
    ids, lp = argmax_logprob(logits)
    err = (lp - ref_lp).abs()
    measure.update(max_abs=err.max().item(), mean_abs=err.mean().item(), atol=K4_LOGPROB_ATOL,
                   rows=logits.shape[0], ids_equal=bool(torch.equal(ids, ref_ids)))
    assert [ids[r].item() for r in ties] == [cols[0] for cols in ties.values()]
    assert torch.equal(ids, ref_ids)
    assert err.max().item() <= K4_LOGPROB_ATOL


def test_sampler_mixed_batch_matches_its_parts():
    """sample() on a batch mixing greedy and sampled rows: greedy rows are K4's argmax and
    logprob, and sampled rows draw exactly what they draw when the batch is all sampled (the
    path that runs their full tempered log_softmax)."""
    import paged_kernel_engine as pke
    from paged_attention import argmax_logprob
    from types import SimpleNamespace as NS
    g = torch.Generator(device="cuda").manual_seed(1)
    logits = (torch.randn(9, 151936, device="cuda", generator=g) * 4).to(torch.bfloat16)
    spec = [(0, 1), (1, 1), (0.7, 1), (0, 1), (1, 0.9), (1.3, 1), (0, 1), (1, 0.5), (0.9, 0.95)]
    reqs = lambda: [NS(temperature=t, top_p=p, generator=pke._generator(i)) for i, (t, p) in enumerate(spec)]
    ids, lps = pke.sample(logits, reqs())
    greedy = [i for i, (t, _) in enumerate(spec) if t == 0]
    sampled = [i for i, (t, _) in enumerate(spec) if t > 0]
    k_ids, k_lps = argmax_logprob(logits)
    assert torch.equal(ids[greedy], k_ids[greedy]) and torch.equal(lps[greedy], k_lps[greedy])
    alone_ids, alone_lps = pke.sample(logits[sampled], [reqs()[i] for i in sampled])
    assert torch.equal(ids[sampled], alone_ids) and torch.equal(lps[sampled], alone_lps)


# K6: K5 for a prompt chunk's causal queries. Segments (start, len) put chunks at position 0 and
# after earlier chunks, on and off block edges (15/16/17, 33), within one tile and across many
# (256 tokens after 100), and late in a long sequence.
K6_SEGMENTS = [(0, 1), (0, 16), (0, 17), (15, 1), (16, 16), (33, 40), (100, 256), (500, 7), (1000, 128), (2000, 48)]


def _k6_case(dtype, segments=K6_SEGMENTS, seed=0):
    hq, hkv, d, blk = 12, 2, 128, 16
    g = torch.Generator(device="cuda").manual_seed(seed)
    nb = [math.ceil((s + n) / blk) for s, n in segments]
    num_blocks = sum(nb) + 8
    perm = torch.randperm(num_blocks, device="cuda", generator=g).to(torch.int32)
    bt = torch.zeros(len(segments), max(nb), dtype=torch.int32, device="cuda")
    cur = 0
    for i, n in enumerate(nb):
        bt[i, :n] = perm[cur:cur + n]
        cur += n
    k_pool = torch.randn(num_blocks, hkv, blk, d, device="cuda", generator=g).to(dtype)
    v_pool = torch.randn(num_blocks, hkv, blk, d, device="cuda", generator=g).to(dtype)
    lens = [n for _, n in segments]
    q = torch.randn(sum(lens), hq, d, device="cuda", generator=g).to(dtype)
    i32 = lambda xs: torch.tensor(xs, dtype=torch.int32, device="cuda")
    offs = [sum(lens[:i]) for i in range(len(lens))]
    return q, k_pool, v_pool, bt, i32([s for s, _ in segments]), i32(lens), i32(offs), hkv, d ** -0.5


def _k6_reference(q, k_pool, v_pool, bt, starts, lens, offs, hkv, scale, sdpa_bf16=False):
    """Each segment's queries against its gathered K/V, causal at an offset: in fp32 (the
    reference) or as PyTorch's own bf16 SDPA on the same inputs."""
    import torch.nn.functional as F
    T, hq, d = q.shape
    out = torch.zeros(T, hq, d, device="cuda", dtype=torch.bfloat16 if sdpa_bf16 else torch.float32)
    for i in range(bt.shape[0]):
        s, n, o = int(starts[i]), int(lens[i]), int(offs[i])
        L = s + n
        ids = bt[i, :math.ceil(L / k_pool.shape[2])].long()
        k = k_pool[ids].permute(1, 0, 2, 3).reshape(hkv, -1, d)[:, :L].repeat_interleave(hq // hkv, 0)
        v = v_pool[ids].permute(1, 0, 2, 3).reshape(hkv, -1, d)[:, :L].repeat_interleave(hq // hkv, 0)
        causal = torch.arange(L, device="cuda")[None, :] <= (s + torch.arange(n, device="cuda"))[:, None]
        qs = q[o:o + n].transpose(0, 1)
        if sdpa_bf16:
            out[o:o + n] = F.scaled_dot_product_attention(qs[None], k[None], v[None], attn_mask=causal,
                                                          scale=scale)[0].transpose(0, 1)
        else:
            sc = torch.einsum("htd,hld->htl", qs.float(), k.float()) * scale
            p = torch.softmax(sc.masked_fill(~causal[None], float("-inf")), -1)
            out[o:o + n] = torch.einsum("htl,hld->thd", p, v.float())
    return out


def test_k6_prefill_fp32(measure):
    from paged_attention import paged_prefill_gqa
    case = _k6_case(torch.float32)
    got = paged_prefill_gqa(*case)
    ref = _k6_reference(*case)
    measure.update(_err(got, ref), dtype="float32", atol=1e-3)
    assert torch.allclose(got, ref, atol=1e-3)


def test_k6_prefill_bf16_vs_fp32_reference(measure):
    """K6 rounds p to bf16 before P @ V, as K5 does; its reference is PyTorch's bf16 SDPA on the same
    gathered inputs, which it must match within K3's BF16_VS_SDPA_FACTOR."""
    from paged_attention import paged_prefill_gqa
    q, k_pool, v_pool, *rest = _k6_case(torch.bfloat16)
    ref = _k6_reference(q.float(), k_pool.float(), v_pool.float(), *rest)
    got = paged_prefill_gqa(q, k_pool, v_pool, *rest)
    sdpa = _k6_reference(q, k_pool, v_pool, *rest, sdpa_bf16=True)
    kernel_err, sdpa_err = _err(got, ref), _err(sdpa, ref)
    measure.update(kernel=kernel_err, sdpa_bf16=sdpa_err)
    assert got.dtype == torch.bfloat16
    assert torch.isfinite(got.float()).all()
    for key in ("max_abs", "mean_abs"):
        assert kernel_err[key] <= BF16_VS_SDPA_FACTOR * sdpa_err[key], key


def test_k6_padding_tokens_and_segments():
    """A graph's padding: tokens outside every segment come out 0, an empty segment touches nothing,
    and the real tokens' output is bit-identical to the unpadded call's."""
    from paged_attention import paged_prefill_gqa
    q, k_pool, v_pool, bt, starts, lens, offs, hkv, scale = _k6_case(torch.bfloat16)
    plain = paged_prefill_gqa(q, k_pool, v_pool, bt, starts, lens, offs, hkv, scale)
    T = q.shape[0]
    qp = torch.cat((q, torch.randn(9, *q.shape[1:], device="cuda").to(q.dtype)))
    pad = lambda x, v: torch.cat((x, torch.tensor([v], dtype=x.dtype, device="cuda")))
    got = paged_prefill_gqa(qp, k_pool, v_pool, torch.cat((bt, bt[:1])), pad(starts, 0), pad(lens, 0), pad(offs, T),
                            hkv, scale)
    assert torch.equal(got[:T], plain)
    assert not got[T:].any()
