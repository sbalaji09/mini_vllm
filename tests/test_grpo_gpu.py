"""LoRA weight sync seen by the engine's CUDA graphs, and trainer vs engine logprobs after a
sync. GPU (the graphs are what's under test)."""
import json, os

import pytest
import torch

pytestmark = pytest.mark.gpu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _gsm8k(n):
    with open(os.path.join(ROOT, "bench", "prompts", "gsm8k_test.jsonl")) as f:
        return [json.loads(line)["prompt"] for _, line in zip(range(n), f)]


@pytest.fixture
def lora():
    """Random LoRA on the shared model, restored to the base weights afterwards."""
    import grpo
    from engine import model
    lo = grpo.LoRA(model, engine=None, rank=8, alpha=16, seed=0)   # each check builds and drains its own engines
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for b in lo.B:
            b.copy_(torch.randn(b.shape, generator=g).cuda() * 0.02)
    yield lo
    with torch.no_grad():
        for b in lo.B:
            b.zero_()
    lo.sync()


@pytest.mark.parametrize("kernel", ["k3", "k5", "k5_fused"])
def test_sync_reaches_cuda_graphs(lora, kernel, measure):
    """Graphs captured before a weight change must replay with the new weights: graphed logits
    after sync() equal eager logits (same bucket size, so bit-identical) and differ from the
    logits before it."""
    import paged_kernel_engine as pke
    from engine import tok
    prompts = _gsm8k(8)
    pools = [pke._new_pool(num_blocks=512) for _ in range(2)]
    attn = {"k3": None, "k5": pke.paged_decode_gqa, "k5_fused": pke.paged_decode_gqa}[kernel]
    fused = kernel == "k5_fused"
    if fused:
        pke.fuse_weights()     # before capture: the graphs must read the fused tensors the sync writes through
        # Only q/k/v and gate/up change: o_proj and down_proj aren't fused, and an update through them
        # would move the logits even if the fused tensors never saw the sync.
        import grpo
        with torch.no_grad():
            for i, b in enumerate(lora.B):
                if grpo.TARGETS[i % len(grpo.TARGETS)] in ("self_attn.o_proj", "mlp.down_proj"):
                    b.zero_()
    graphs = pke.DecodeGraphs(pools[1], max_batch=8, max_seq_len=2048, attn=attn, fused=fused)
    pools[0].allocator.allocate()
    tables, toks = [[], []], []
    with torch.no_grad():
        for p in prompts:
            ids = tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                              tokenize=False), return_tensors="pt")["input_ids"].cuda()
            out = pke.model(input_ids=ids, use_cache=True)
            for side in (0, 1):
                tables[side].append(pke.scatter_prompt(pools[side], out.past_key_values))
            toks.append(out.logits[:, -1].argmax(-1, keepdim=True))
        last = torch.cat(toks)
        for side in (0, 1):
            for t in tables[side]:
                assert t.append_token()
        before = graphs(last, tables[1]).float().clone()
        lora.sync()
        # rewrite this step's K/V with the new weights on both sides, then compare
        eager = pke.decode_logits(pools[0], last, tables[0], attn, fused).float()
        graphed = graphs(last, tables[1]).float()
    changed = (graphed - before).abs().max().item()
    measure.update(max_abs_change_from_sync=changed, graphed_vs_eager_max_abs=(graphed - eager).abs().max().item())
    assert torch.equal(graphed, eager)
    assert changed > 0.1
    if fused:
        # the sync wrote through the HF modules; every fused slice must hold exactly what they hold
        nq, nkv = pke.N_Q * pke.HEAD_DIM, pke.N_KV * pke.HEAD_DIM
        for layer, (w, b, gu) in zip(pke.layers, pke._FUSED):
            a, m = layer.self_attn, layer.mlp
            assert torch.equal(w[:nq], a.q_proj.weight) and torch.equal(w[nq:nq + nkv], a.k_proj.weight)
            assert torch.equal(w[nq + nkv:], a.v_proj.weight) and torch.equal(b[:nq], a.q_proj.bias)
            assert torch.equal(gu[:m.gate_proj.out_features], m.gate_proj.weight)
            assert torch.equal(gu[m.gate_proj.out_features:], m.up_proj.weight)


def test_trainer_logprobs_track_the_engine_after_sync(lora, measure):
    """Sample through the graphed engine with LoRA merged, recompute with the trainer's forward
    (hooks attached). The mismatch must stay at the base model's bf16 level: if the engine ran
    stale weights it would be the size of the LoRA change instead."""
    import grpo
    from engine import model
    from paged_kernel_engine import PagedKernelEngine
    prompts = _gsm8k(4)

    def sample():
        eng = PagedKernelEngine(max_batch_size=16, num_blocks=1024)
        reqs = [r for i, p in enumerate(prompts)
                for r in eng.submit_group(p, 4, max_new_tokens=64, temperature=1.0, seed=i)]
        eng.run()
        return reqs

    def mismatch(reqs):
        with torch.no_grad(), lora.attached():
            lp = grpo.token_logprobs(model, [(r.prompt_ids, r.output_ids) for r in reqs])
        old = torch.cat([torch.tensor(r.logprobs) for r in reqs]).cuda()
        return (lp - old).abs().mean().item()

    base_reqs = sample()
    base = mismatch(base_reqs)
    lora.sync()
    merged = mismatch(sample())
    # what a trainer would see if the engine had kept sampling with the old weights
    stale = mismatch(base_reqs)
    measure.update(base_mean_abs=base, merged_mean_abs=merged, stale_mean_abs=stale)
    bound = 2 * base + 1e-3
    assert stale > bound, "the LoRA change is too small for this test to detect stale weights"
    assert merged < bound, (base, merged)
