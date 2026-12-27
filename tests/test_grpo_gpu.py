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


@pytest.mark.parametrize("kernel", ["k3", "k5"])
def test_sync_reaches_cuda_graphs(lora, kernel, measure):
    """Graphs captured before a weight change must replay with the new weights: graphed logits
    after sync() equal eager logits (same bucket size, so bit-identical) and differ from the
    logits before it."""
    import paged_kernel_engine as pke
    from engine import tok
    prompts = _gsm8k(8)
    pools = [pke._new_pool(num_blocks=512) for _ in range(2)]
    attn = {"k3": None, "k5": pke.paged_decode_gqa}[kernel]
    graphs = pke.DecodeGraphs(pools[1], max_batch=8, max_seq_len=2048, attn=attn)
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
        eager = pke.decode_logits(pools[0], last, tables[0], attn).float()
        graphed = graphs(last, tables[1]).float()
    changed = (graphed - before).abs().max().item()
    measure.update(max_abs_change_from_sync=changed, graphed_vs_eager_max_abs=(graphed - eager).abs().max().item())
    assert torch.equal(graphed, eager)
    assert changed > 0.1


def test_sync_reaches_prefill_graphs(lora, measure):
    """Prefill graphs captured before a weight change must replay with the new weights: after sync()
    the graph's first-token logits equal an eager _prefill_forward on the same padded inputs and
    differ from the graph's own logits before it."""
    import paged_kernel_engine as pke
    from engine import tok
    seqs = [tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                        tokenize=False))["input_ids"] for p in _gsm8k(4)]
    pools = [pke._new_pool(num_blocks=512) for _ in range(2)]
    graphs = pke.PrefillGraphs(pools[1], max_rows=8)
    assert pools[0].allocator.allocate() == graphs.scratch
    T = graphs.bucket(sum(map(len, seqs)), len(seqs))

    def tables(kv):
        ts = [kv.new_table() for _ in seqs]
        assert all(t.reserve(len(s)) for t, s in zip(ts, seqs))
        return ts
    with torch.no_grad():
        before = graphs(seqs, tables(pools[1]))[0].float().clone()
        lora.sync()
        after = graphs(seqs, tables(pools[1]))[0].float()
        x = [torch.tensor(a, dtype=torch.long, device="cuda")
             for a in pke.prefill_inputs(seqs, tables(pools[0]), pad_to=T, rows=8, scratch=graphs.scratch)]
        eager = pke._prefill_forward(pools[0], *x)[:len(seqs)].float()
    changed = (after - before).abs().max().item()
    measure.update(max_abs_change_from_sync=changed, graphed_vs_eager_max_abs=(after - eager).abs().max().item())
    assert torch.equal(after, eager)
    assert changed > 0.1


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
