"""engine.static_batch_generate must not change the shared tokenizer (the engines, the trainer
and gsm8k.py use the same module-global one), and its greedy outputs on CPU/fp32 must equal
generating each prompt alone."""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="exactness claim is CPU/fp32")


def test_static_batch_leaves_the_tokenizer_alone_and_matches_generate():
    from engine import generate, static_batch_generate, tok
    before = (tok.padding_side, tok.pad_token, tok.pad_token_id)
    # different lengths, so the shorter prompts are left-padded; 24 tokens is long enough that a
    # batch attending to its padding changes an output (it does for "What is 2+2?")
    prompts = ["Hi.", "Explain what a KV cache is in two sentences.", "What is 2+2?"]
    out = static_batch_generate(prompts, max_new_tokens=24)
    assert (tok.padding_side, tok.pad_token, tok.pad_token_id) == before
    assert out["output_ids"] == [generate(p, max_new_tokens=24)["output_ids"] for p in prompts]
