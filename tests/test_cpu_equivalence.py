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


@pytest.mark.parametrize("kw", [{}, {"prefill_batch_tokens": 8192, "min_admit": 4}])
@pytest.mark.parametrize("batch", [1, 4])
def test_kernel_engine_matches_generate(reference, batch, kw):
    """paged_kernel_engine on CPU runs decode attention through _paged_decode_torch (Triton has
    no CPU backend); everything else (admission, prefill, K/V writes, stopping) is the GPU code."""
    from paged_kernel_engine import PagedKernelEngine
    got, eng = _run(PagedKernelEngine, batch, num_blocks=512, **kw)
    assert got == reference
    assert eng.kv.allocator.num_free() == 512, "KV blocks leaked"
