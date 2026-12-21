"""Writing the policy weights in place while the engine has requests in flight would leave those
sequences continuing on K/V computed with the old weights. LoRA refuses (raises) unless the
engine it shares weights with is idle. CPU, real engine."""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="CPU test")


def test_weight_writes_refuse_while_the_engine_has_requests():
    import grpo
    from engine import model
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=2, num_blocks=64)
    lora = grpo.LoRA(model, engine=eng, rank=2, alpha=2)
    try:
        eng.submit("Hi.", max_new_tokens=4)
        with pytest.raises(RuntimeError, match="in flight"):
            lora.sync()                 # waiting
        eng.step()
        assert eng.running
        before = {k: [t.clone() for t in v] for k, v in lora.state().items()}   # state() aliases A on CPU
        new = {"A": [a + 1 for a in before["A"]], "B": before["B"]}
        for write in (lora.sync, lora.restore, lambda: lora.load(new)):
            with pytest.raises(RuntimeError, match="in flight"):
                write()                 # running
        assert all(torch.equal(a, b) for a, b in zip(lora.state()["A"], before["A"])), "a refused load changed A"
        eng.run()
        lora.sync()                     # idle: allowed
    finally:
        eng.run()
        lora.restore()
