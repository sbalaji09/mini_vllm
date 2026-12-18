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
