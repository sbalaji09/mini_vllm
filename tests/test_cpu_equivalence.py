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


@pytest.mark.parametrize("kw", [{}, {"prefill_batch_tokens": None, "min_admit": 1, "mixed_budget": None},
                                {"mixed_budget": None},
                                {"prefill_batch_tokens": 8192, "packed_prefill": False, "mixed_budget": None}],
                         ids=["default_mixed", "serial", "packed", "padded"])
@pytest.mark.parametrize("batch", [1, 4])
def test_kernel_engine_matches_generate(reference, batch, kw):
    """paged_kernel_engine on CPU runs decode attention through _paged_decode_torch (Triton has
    no CPU backend); everything else (admission, prefill, K/V writes, stopping) is the GPU code.
    The default rides prompts on decode steps; the others prefill each admission separately."""
    from paged_kernel_engine import PagedKernelEngine
    got, eng = _run(PagedKernelEngine, batch, num_blocks=512, **kw)
    assert got == reference
    assert eng.kv.allocator.num_free() == 512, "KV blocks leaked"
    if "mixed_budget" not in kw:
        assert eng.mixed_budget == 256 and eng.mixed_log and not eng.prefill_log
        return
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


@pytest.mark.parametrize("kw", [{}, {"mixed_budget": None},
                                {"prefill_batch_tokens": 8192, "min_admit": 4, "packed_prefill": False, "mixed_budget": None}],
                         ids=["default_mixed", "packed", "padded_min4"])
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


@pytest.mark.parametrize("kw", [{}, {"mixed_budget": None}], ids=["default_mixed", "separate_prefill"])
@pytest.mark.parametrize("px", [46, 47])
def test_admission_keeps_blocks_running_rows_may_still_grow_into(px, kw):
    """X (cap 16) is running when Y (32 tokens, cap 16: 3 blocks) arrives. X can still grow into
    a 4th block. With 6 blocks, admitting Y would leave X short later; Y must wait for X."""
    from paged_kernel_engine import PagedKernelEngine

    def run(num_blocks):
        eng = PagedKernelEngine(max_batch_size=2, num_blocks=num_blocks, **kw)
        x = eng.submit("x", max_new_tokens=16)
        x.prompt_ids = list(range(1000, 1000 + px))
        eng.step()
        y = eng.submit("y", max_new_tokens=16)
        y.prompt_ids = list(range(2000, 2032))
        eng.run()
        assert eng.kv.allocator.num_free() == num_blocks
        return [x.output_ids, y.output_ids]

    assert run(6) == run(64)


@pytest.mark.parametrize("kw", [{}, {"mixed_budget": None}], ids=["default_mixed", "separate_prefill"])
def test_request_that_can_never_fit_raises_and_is_dropped(kw):
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=2, num_blocks=4, **kw)
    eng.submit("x", max_new_tokens=64)
    with pytest.raises(RuntimeError, match="can never fit"):
        eng.run()
    ok = eng.submit("Hi.", max_new_tokens=2)
    eng.run()
    assert len(ok.output_ids) == 2


@pytest.mark.parametrize("kw", [{}, {"mixed_budget": None}], ids=["default_mixed", "separate_prefill"])
@pytest.mark.parametrize("p", [32, 31])
def test_max_new_tokens_one_on_a_block_boundary(p, kw):
    """One new token needs no decode step, so no block beyond the prompt's (round-2 review: the
    extra decode step that max_new_tokens=1 used to run crashed on a full last block)."""
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=2, num_blocks=2, **kw)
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


HAMLET = ("Summarize the plot of Hamlet in one paragraph, covering every act, the main characters, and "
          "the ending, and explain why the play is still performed today.")
# The second prompt has its own system message: every other prompt opens with the same ~30-token
# chat-template prefix, so a chunk reading another prompt's first blocks would see identical K/V.
MIXED_PROMPTS = ["Hi.", [{"role": "system", "content": "Answer in French."},
                         {"role": "user", "content": "Name three primary colors."}],
                 "What is 2+2?", TARGET, HAMLET + " " + HAMLET, HAMLET, OTHERS[2]]


def _mixed_run(**kw):
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=4, num_blocks=512, min_admit=1, **kw)
    reqs = [eng.submit(p, max_new_tokens=CAP) for p in MIXED_PROMPTS]
    reqs += eng.submit_group("Name three primary colors.", 2, max_new_tokens=CAP)
    reqs.append(eng.submit("What is 2+2?", max_new_tokens=CAP, temperature=1.0, seed=7))
    reqs.append(eng.submit("Hi.", max_new_tokens=1))
    done = {r.id: r for r in eng.run()}
    return [done[r.id] for r in reqs], eng


def test_mixed_steps_match_separate_prefill(measure):
    """Prompts ride on decode steps, 40 prompt tokens per step, FIFO, the last prompt of a step split
    where the budget ends; a chunk attends through _paged_prefill_torch (K6's CPU twin) to its
    prompt's K/V in the pool. In fp32 every request's tokens must equal the engine without mixed
    steps, and its logprobs must agree to fp32 noise. The schedule is checked too, so the comparison
    covers what it claims: the ~95-token prompt split into chunks starting at 0, 40 and 80 (mid-
    block), steps holding several chunks, non-final chunks (which must not emit a token), chunks
    sharing steps with decode rows, a group (submit_group), a sampled request (seeded) and one that
    finishes on its first token."""
    ref, _ = _mixed_run(mixed_budget=None)
    got, eng = _mixed_run(mixed_budget=40)
    lens = [len(r.prompt_ids) for r in got]
    assert lens[4] > 80, lens
    assert not eng.prefill_log
    assert any(chunks > final for _, _, chunks, final in eng.mixed_log), eng.mixed_log
    assert max(chunks for _, _, chunks, _ in eng.mixed_log) >= 2, eng.mixed_log
    assert any(rows for rows, _, _, _ in eng.mixed_log), eng.mixed_log
    assert len(got[-1].output_ids) == 1
    worst = max(abs(a - b) for x, y in zip(ref, got) for a, b in zip(x.logprobs, y.logprobs))
    # Measured on these 11 sequences: 2.5e-5 max abs (fp32). Seeded bugs (a chunk after the first
    # at the wrong position, attending before its K/V is written, a non-final chunk emitting a
    # token, logits read one token early) change tokens.
    measure.update(mixed_steps=eng.mixed_log, max_abs_logprob_diff=worst)
    assert [r.output_ids for r in got] == [r.output_ids for r in ref]
    assert worst < 1e-4, worst
    assert eng.kv.allocator.num_free() == 512, "KV blocks leaked"
