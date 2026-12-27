"""B2 and its scheduler.py twin: greedy continuous-batching output must equal engine.generate()
token for token, alone and inside a mixed-length batch.

CPU/fp32 only. That is the setting where the claim is exact. On GPU (bf16) batched and
single-sequence runs can legitimately differ in late tokens; tests/test_kernel_engine.py
quantifies that instead.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="exactness claim is CPU/fp32")

TARGET = "Explain what a KV cache is in two sentences."
OTHERS = ["Hi.", "What is 2+2?",
          "Write a long, detailed, multi-paragraph essay about how CPUs work."]
CAP = 24


@pytest.fixture(scope="module")
def reference():
    from engine import generate
    return generate(TARGET, max_new_tokens=CAP)["output_ids"]


def _run(engine_cls, batch, **kw):
    eng = engine_cls(max_batch_size=batch, **kw)
    target = eng.submit(TARGET, max_new_tokens=CAP)
    if batch > 1:
        for p in OTHERS:
            eng.submit(p, max_new_tokens=CAP)
    return {r.id: r.output_ids for r in eng.run()}[target.id], eng


@pytest.mark.parametrize("batch", [1, 4])
def test_paged_engine_b2(reference, batch):
    from paged_engine import PagedContinuousBatchingEngine
    got, eng = _run(PagedContinuousBatchingEngine, batch, num_blocks=512)
    assert got == reference
    assert eng.kv.allocator.num_free() == 512, "KV blocks leaked"


@pytest.mark.parametrize("batch", [1, 4])
def test_scheduler_matches_generate(reference, batch):
    from scheduler import ContinuousBatchingEngine
    got, _ = _run(ContinuousBatchingEngine, batch)
    assert got == reference


def test_left_padded_prefill_matches_single_prompt_prefill():
    """The batched prefill input (engine.left_padded_batch) must give each prompt the same K/V
    as prefilling it alone. fp32 on CPU, so any padding, position or mask bug shows up above
    rounding noise."""
    import json, os
    from engine import left_padded_batch, model, tok
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "bench", "prompts", "dolly15k.jsonl")) as f:
        prompts = [json.loads(line)["prompt"] for _, line in zip(range(6), f)]
    seqs = [tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                        tokenize=False))["input_ids"] for p in prompts]
    ids, mask, positions = left_padded_batch(seqs)
    L = ids.shape[1]
    with torch.no_grad():
        batched = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True)
        worst = 0.0
        for i, s in enumerate(seqs):
            alone = model(input_ids=torch.tensor([s]), use_cache=True)
            assert alone.logits[0, -1].argmax() == batched.logits[i, -1].argmax()
            for l in (0, 13, 27):
                for name in ("keys", "values"):
                    a = getattr(alone.past_key_values.layers[l], name)[0]
                    b = getattr(batched.past_key_values.layers[l], name)[i, :, L - len(s):]
                    worst = max(worst, ((a - b).norm() / a.norm()).item())
    assert worst < 1e-4, worst   # measured 8e-6 at layer 27; a wrong position or mask is O(1)


def test_packed_prefill_matches_single_prompt_prefill(measure):
    """One packed forward (engine.packed_batch: prompts back to back, positions restarting,
    block-diagonal causal mask, logits_to_keep at each prompt's last token) must give every
    prompt the K/V and first-token logits of prefilling it alone. fp32 on CPU. Both checks are
    needed: positions that fail to restart leave the logits right (RoPE is relative inside a
    prompt) and only the K/V wrong, while a mask that crosses prompts breaks both."""
    import json, os
    from engine import model, packed_batch, tok
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "bench", "prompts", "dolly15k.jsonl")) as f:
        prompts = [json.loads(line)["prompt"] for _, line in zip(range(6), f)]
    seqs = [tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                        tokenize=False))["input_ids"] for p in prompts]
    ids, mask, positions, last = packed_batch(seqs)
    with torch.no_grad():
        packed = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True,
                       logits_to_keep=last)
        assert packed.logits.shape[:2] == (1, len(seqs))
        kv_worst = logit_worst = 0.0
        start = 0
        for i, s in enumerate(seqs):
            alone = model(input_ids=torch.tensor([s]), use_cache=True)
            logit_worst = max(logit_worst, (alone.logits[0, -1] - packed.logits[0, i]).abs().max().item())
            for l in (0, 13, 27):
                for name in ("keys", "values"):
                    a = getattr(alone.past_key_values.layers[l], name)[0]
                    b = getattr(packed.past_key_values.layers[l], name)[0, :, start:start + len(s)]
                    kv_worst = max(kv_worst, ((a - b).norm() / a.norm()).item())
            start += len(s)
    # Measured on these 6 prompts: K/V 8.0e-6 relative, logits 7.5e-5 max abs (logits are O(10)). A
    # mask that crosses prompts gave 0.99 and 21 on 4 of them; positions that don't restart gave 0.84 on K/V.
    measure.update(kv_max_rel_norm_err=kv_worst, first_token_logit_max_abs_err=logit_worst, n_prompts=len(seqs))
    assert kv_worst < 1e-4, kv_worst
    assert logit_worst < 5e-4, logit_worst


def _owned_prefill_case(pad):
    """Six Dolly prompts through one _prefill_forward into an fp32 pool whose every slot starts at
    NaN, optionally padded by `pad` tokens; and each prompt alone through HF."""
    import json, os
    import paged_kernel_engine as pke
    from engine import model, tok
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "bench", "prompts", "dolly15k.jsonl")) as f:
        prompts = [json.loads(line)["prompt"] for _, line in zip(range(6), f)]
    seqs = [tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                        tokenize=False))["input_ids"] for p in prompts]
    kv = pke._new_pool(num_blocks=64)
    for pool in (kv.k_pool, kv.v_pool):
        for t in pool:
            t.fill_(float("nan"))
    scratch = kv.allocator.allocate()
    tables = [kv.new_table() for _ in seqs]
    assert all(t.reserve(len(s)) for t, s in zip(tables, seqs))
    T = sum(map(len, seqs)) + pad
    x = [torch.tensor(a, dtype=torch.long) for a in pke.prefill_inputs(seqs, tables, pad_to=T, rows=len(seqs) + 2,
                                                                       scratch=scratch)]
    with torch.no_grad():
        logits = pke._prefill_forward(kv, *x)
        alone = [model(input_ids=torch.tensor([s]), use_cache=True) for s in seqs]
    return kv, scratch, seqs, tables, logits, alone


@pytest.mark.parametrize("pad", [0, 37], ids=["exact", "padded"])
def test_owned_prefill_matches_single_prompt_prefill(pad, measure):
    """_prefill_forward (the model's own modules, SDPA with the block-diagonal causal mask, K/V
    written into the pool through the slot mapping, logits only at each prompt's last token) must
    give every prompt the K/V and first-token logits of prefilling it alone through HF. fp32 on
    CPU. Padding tokens must change nothing real and write nowhere but the scratch slot."""
    kv, scratch, seqs, tables, logits, alone = _owned_prefill_case(pad)
    kv_worst = logit_worst = 0.0
    for i, (s, t, a) in enumerate(zip(seqs, tables, alone)):
        logit_worst = max(logit_worst, (a.logits[0, -1] - logits[i]).abs().max().item())
        blocks = torch.tensor(t.block_ids)
        for l in (0, 13, 27):
            for pool, name in ((kv.k_pool, "keys"), (kv.v_pool, "values")):
                ref = getattr(a.past_key_values.layers[l], name)[0]                       # [H, L, D]
                got = pool[l][blocks].permute(1, 0, 2, 3).reshape(ref.shape[0], -1, ref.shape[2])[:, :len(s)]
                kv_worst = max(kv_worst, ((ref - got).norm() / ref.norm()).item())
    used = {b for t in tables for b in t.block_ids} | {scratch}
    untouched = [b for b in range(kv.allocator.num_blocks) if b not in used]
    clean = all(torch.isnan(pool[l][untouched]).all() for pool in (kv.k_pool, kv.v_pool) for l in range(len(pool)))
    measure.update(kv_max_rel_norm_err=kv_worst, first_token_logit_max_abs_err=logit_worst, pad_tokens=pad)
    # Measured 8.0e-6 (K/V) and 7.5e-5 (logits), the HF packed path's own figures; same bounds as
    # test_packed_prefill_matches_single_prompt_prefill. A crossing mask, positions that don't
    # restart, padding writing a real slot and an off-by-one last index each fail.
    assert kv_worst < 1e-4, kv_worst
    assert logit_worst < 5e-4, logit_worst
    assert torch.isfinite(logits).all()
    assert clean, "a forward wrote K/V into a block no prompt owns"


@pytest.mark.parametrize("kw", [{"prefill_batch_tokens": None, "min_admit": 1}, {},
                                {"prefill_batch_tokens": 8192, "packed_prefill": False}, {"prefill_graphs": True}],
                         ids=["serial", "default_packed", "padded", "owned_prefill"])
@pytest.mark.parametrize("batch", [1, 4])
def test_kernel_engine_matches_generate(reference, batch, kw):
    """paged_kernel_engine on CPU runs decode attention through _paged_decode_torch (Triton has
    no CPU backend); everything else (admission, prefill, K/V writes, stopping) is the GPU code."""
    from paged_kernel_engine import PagedKernelEngine
    got, eng = _run(PagedKernelEngine, batch, num_blocks=512, **kw)
    assert got == reference
    assert eng.kv.allocator.num_free() == 512, "KV blocks leaked"
    run, real = (sum(x) for x in list(zip(*eng.prefill_log))[:2])
    if batch > 1 and kw.get("prefill_batch_tokens", 2048):
        assert len(eng.prefill_log) == 1   # all four admitted together share one forward
    if kw.get("packed_prefill", True):
        assert run == real
    elif batch > 1:
        assert run > real   # mixed lengths, left-padded


def test_paged_decode_torch_matches_dense_attention():
    """The CPU attention path against dense GQA attention over the same tokens laid out
    contiguously. Shuffled physical blocks and lengths that end mid-block, so a wrong block
    lookup, length, scale or head grouping shows up far above fp32 rounding."""
    from paged_kernel_engine import _paged_decode_torch, BLOCK_SIZE
    g = torch.Generator().manual_seed(0)
    R, n_q, n_kv, d, n_blocks = 3, 12, 2, 16, 32
    k_pool = torch.randn(n_blocks, n_kv, BLOCK_SIZE, d, generator=g)
    v_pool = torch.randn(n_blocks, n_kv, BLOCK_SIZE, d, generator=g)
    q = torch.randn(R, n_q, d, generator=g)
    seq_lens = torch.tensor([1, 17, 40], dtype=torch.int32)
    perm = torch.randperm(n_blocks, generator=g)
    bt = torch.stack([perm[4 * r:4 * r + 4] for r in range(R)]).to(torch.int32)
    got = _paged_decode_torch(q, k_pool, v_pool, bt, seq_lens, n_kv, d ** -0.5)
    for r in range(R):
        L = int(seq_lens[r])
        pos = torch.arange(L)
        k = k_pool[bt[r, pos // BLOCK_SIZE].long(), :, pos % BLOCK_SIZE].transpose(0, 1)  # [n_kv, L, d]
        v = v_pool[bt[r, pos // BLOCK_SIZE].long(), :, pos % BLOCK_SIZE].transpose(0, 1)
        k, v = k.repeat_interleave(n_q // n_kv, 0), v.repeat_interleave(n_q // n_kv, 0)
        ref = torch.nn.functional.scaled_dot_product_attention(q[r][:, None], k, v)[:, 0]
        assert torch.allclose(got[r], ref, atol=1e-5), (r, (got[r] - ref).abs().max())


@pytest.mark.parametrize("kw", [{}, {"prefill_batch_tokens": 8192, "min_admit": 4, "packed_prefill": False}],
                         ids=["default_packed", "padded_min4"])
@pytest.mark.parametrize("p", [47, 48])
def test_admission_reserves_each_sequences_whole_answer(p, kw):
    """Two groups of 4 samples, cap 16. A 47- or 48-token prompt has 2 or 3 full blocks shared
    and each sample needs 1 or 2 blocks of its own to reach its final length, so one group needs
    6 or 7 blocks. A pool that holds one group but not two must run the second after the first
    finishes, with every sample complete. Charging only prompt blocks (round 1) or only the next
    decode step's block (round 2) admitted both groups and cut every sample to 1-2 tokens."""
    from paged_kernel_engine import PagedKernelEngine
    one_group = 2 + 4 * 2 if p == 47 else 3 + 4 * 1
    # the largest pool that can't hold both groups: an undercounting budget admits both

    def run(num_blocks):
        eng = PagedKernelEngine(max_batch_size=8, num_blocks=num_blocks, **kw)
        groups = [eng.submit_group(s, 4, max_new_tokens=16) for s in ("a", "b")]
        for g, base in zip(groups, (1000, 2000)):
            g[0].prompt_ids = list(range(base, base + p))
        eng.run()
        assert eng.kv.allocator.num_free() == num_blocks
        return [r.output_ids for g in groups for r in g]

    assert run(2 * one_group - 1) == run(64)


@pytest.mark.parametrize("px", [46, 47])
def test_admission_keeps_blocks_running_rows_may_still_grow_into(px):
    """X (cap 16) is running when Y (32 tokens, cap 16: 3 blocks) arrives. X can still grow into
    a 4th block. With 6 blocks, admitting Y would leave X short later; Y must wait for X."""
    from paged_kernel_engine import PagedKernelEngine

    def run(num_blocks):
        eng = PagedKernelEngine(max_batch_size=2, num_blocks=num_blocks)
        x = eng.submit("x", max_new_tokens=16)
        x.prompt_ids = list(range(1000, 1000 + px))
        eng.step()
        y = eng.submit("y", max_new_tokens=16)
        y.prompt_ids = list(range(2000, 2032))
        eng.run()
        assert eng.kv.allocator.num_free() == num_blocks
        return [x.output_ids, y.output_ids]

    assert run(6) == run(64)


def test_request_that_can_never_fit_raises_and_is_dropped():
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=2, num_blocks=4)
    eng.submit("x", max_new_tokens=64)
    with pytest.raises(RuntimeError, match="can never fit"):
        eng.run()
    ok = eng.submit("Hi.", max_new_tokens=2)
    eng.run()
    assert len(ok.output_ids) == 2


@pytest.mark.parametrize("p", [32, 31])
def test_max_new_tokens_one_on_a_block_boundary(p):
    """One new token needs no decode step, so no block beyond the prompt's (round-2 review: the
    extra decode step that max_new_tokens=1 used to run crashed on a full last block)."""
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=2, num_blocks=2)
    r = eng.submit("x", max_new_tokens=1)
    r.prompt_ids = list(range(1000, 1000 + p))
    eng.run()
    assert len(r.output_ids) == 1 and eng.kv.allocator.num_free() == 2


def test_zero_new_tokens_is_rejected():
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=2, num_blocks=8)
    for submit in (lambda: eng.submit("x", max_new_tokens=0), lambda: eng.submit_group("x", 2, max_new_tokens=0)):
        with pytest.raises(ValueError):
            submit()
