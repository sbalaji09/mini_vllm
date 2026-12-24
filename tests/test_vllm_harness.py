"""The harness pieces the vLLM comparison rests on, checked against the real engine (CPU):
the token ids vLLM is fed, and report.py's replay of the engine's prefill padding."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _dolly(n):
    with open(os.path.join(ROOT, "bench", "prompts", "dolly15k.jsonl")) as f:
        return [json.loads(line)["prompt"] for _, line in zip(range(n), f)]


def test_prompt_ids_are_what_the_engine_prefills():
    import ab_benchmark as ab
    from paged_kernel_engine import PagedKernelEngine
    prompts = _dolly(50)
    eng = PagedKernelEngine(max_batch_size=4, num_blocks=64)
    assert ab.prompt_ids(prompts) == [eng._prompt_ids(eng.submit(p, max_new_tokens=4)) for p in prompts]


def test_padded_prefill_replay_matches_the_engine():
    """report._padded regroups requests by admission step (shared first-token stamp) and replays
    the engine's split rule; it must reproduce the forwards _admit actually issues."""
    import report
    from paged_kernel_engine import PagedKernelEngine
    # lengths chosen so groups split on the 8192-token budget; admissions of uneven size, as when
    # slots free up a few at a time mid-run
    lens = [5, 900, 300, 2000, 40, 1500, 700, 64, 3000, 120, 800, 1100, 16, 2500, 4000, 33]
    eng = PagedKernelEngine(max_batch_size=8, num_blocks=4096, prefill_batch_tokens=8192, min_admit=1,
                            packed_prefill=False)
    forwards, records = [], []
    eng._prefill = lambda group: forwards.append([len(r.prompt_ids) for r in group])
    for n in lens:
        eng.submit(list(range(1, n + 1)), max_new_tokens=1)
    for step, size in enumerate([3, 8, 1, 4]):
        eng.max_batch_size = size
        before = list(eng.waiting)
        eng._admit()
        admitted = [r for r in before if r not in eng.waiting]
        assert len(admitted) == size
        records += [{"first": step, "prompt_tokens": len(r.prompt_ids)} for r in admitted]
    assert not eng.waiting
    assert report._padded(records) == (sum(len(g) * max(g) for g in forwards), len(forwards))
