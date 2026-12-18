"""Kernel-engine behaviour the RL rollout loop relies on: stopping, run() bookkeeping, the
max_new_tokens cap, and prompt forms. CPU (the engine's torch attention path), greedy."""
import pytest
import torch

pytestmark = pytest.mark.skipif(torch.cuda.is_available(), reason="CPU behaviour tests; GPU suite covers numerics")

PROMPT = "Name three primary colors."


def _engine(**kw):
    from paged_kernel_engine import PagedKernelEngine
    return PagedKernelEngine(**{"max_batch_size": 4, "num_blocks": 256, **kw})


def _greedy(prompt=PROMPT, n=8):
    eng = _engine()
    r = eng.submit(prompt, max_new_tokens=n)
    eng.run()
    return r.output_ids


def test_eos_ids_are_both_qwen_end_tokens():
    from paged_kernel_engine import EOS_IDS
    assert EOS_IDS == {151643, 151645}
    assert all(type(t) is int for t in EOS_IDS)


@pytest.mark.parametrize("stop_at", [0, 3])   # 0: first token, from prefill; 3: a decode step
def test_any_eos_id_stops_generation(monkeypatch, stop_at):
    import paged_kernel_engine as pke
    ref = _greedy()
    assert ref[stop_at] not in ref[:stop_at]
    monkeypatch.setattr(pke, "EOS_IDS", pke.EOS_IDS | {ref[stop_at]})
    assert _greedy() == ref[:stop_at + 1]


def test_max_new_tokens_one_yields_one_token():
    eng = _engine()
    single = eng.submit(PROMPT, max_new_tokens=1)
    group = eng.submit_group(PROMPT, 3, max_new_tokens=1)
    eng.run()
    assert [len(r.output_ids) for r in [single, *group]] == [1, 1, 1, 1]
    assert eng.kv.allocator.num_free() == 256


def test_run_returns_only_this_calls_completions():
    eng = _engine()
    a = eng.submit(PROMPT, max_new_tokens=2)
    assert [r.id for r in eng.run()] == [a.id]
    b = eng.submit("Hi.", max_new_tokens=2)
    assert [r.id for r in eng.run()] == [b.id]
    assert eng.run() == []


def test_prompt_forms_agree():
    from engine import tok
    msgs = [{"role": "user", "content": PROMPT}]
    ids = tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))["input_ids"]
    eng = _engine()
    reqs = [eng.submit(PROMPT, max_new_tokens=6), eng.submit(msgs, max_new_tokens=6),
            eng.submit(ids, max_new_tokens=6), *eng.submit_group(ids, 2, max_new_tokens=6)]
    eng.run()
    assert len({tuple(r.prompt_ids) for r in reqs}) == 1
    assert len({tuple(r.output_ids) for r in reqs}) == 1


def test_system_message_changes_the_prompt():
    eng = _engine()
    r = eng.submit([{"role": "system", "content": "Answer in French."},
                    {"role": "user", "content": PROMPT}], max_new_tokens=1)
    plain = eng.submit(PROMPT, max_new_tokens=1)
    eng.run()
    assert r.prompt_ids != plain.prompt_ids
