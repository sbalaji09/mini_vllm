"""The default admission threshold, min_admit = max(4, B // 16), and the guard that keeps it from
delaying a short queue. No model forward runs: _prefill is stubbed and running rows are faked."""
from types import SimpleNamespace


def test_default_min_admit_is_the_measured_best_at_both_measured_batch_sizes():
    from paged_kernel_engine import PagedKernelEngine, default_min_admit
    # bench_admit_20261227T043716Z.json: 4 was best at B=32, 8 at B=128
    assert default_min_admit(32) == 4
    assert default_min_admit(128) == 8
    assert PagedKernelEngine(max_batch_size=128, num_blocks=64, cuda_graphs=False).min_admit == 8
    assert PagedKernelEngine(max_batch_size=128, num_blocks=64, cuda_graphs=False, min_admit=1).min_admit == 1


def _engine_with_free_slots(free, B=128):
    """B=128 engine (min_admit 8 by default) with B - free fake rows running, each reserving no
    further KV blocks, and _prefill recording what it would prefill (the separate prefill path, so
    admissions are visible there; the rule is the same with mixed steps)."""
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=B, num_blocks=256, cuda_graphs=False, mixed_budget=None)
    eng.running = [SimpleNamespace(table=SimpleNamespace(length=16, block_ids=[0]), max_new_tokens=1,
                                   output_ids=[0]) for _ in range(B - free)]
    eng.prefilled = []
    eng._prefill = lambda group: eng.prefilled.extend(group)
    return eng


def test_queue_shorter_than_min_admit_is_admitted_at_once():
    eng = _engine_with_free_slots(free=5)
    assert eng.min_admit == 8
    reqs = [eng.submit(list(range(1, 11)), max_new_tokens=4) for _ in range(2)]
    eng._admit()
    assert eng.prefilled == reqs and not eng.waiting


def test_queue_at_least_min_admit_waits_for_min_admit_free_slots():
    eng = _engine_with_free_slots(free=5)
    for _ in range(10):
        eng.submit(list(range(1, 11)), max_new_tokens=4)
    eng._admit()
    assert eng.prefilled == [] and len(eng.waiting) == 10
    eng.running = eng.running[:-3]          # 8 slots free now
    eng._admit()
    assert len(eng.prefilled) == 8 and len(eng.waiting) == 2


def test_request_waits_behind_pending_riders_instead_of_being_dropped():
    """A prompt waiting to ride on a decode step holds KV blocks but is neither running nor in this
    admission's prefill batch. A request that doesn't fit beside it must wait for it, not be dropped
    as one that can never fit the pool."""
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=4, num_blocks=5, cuda_graphs=False, min_admit=1, mixed_budget=64)
    eng._prefill = lambda group: None
    rider = eng.submit(list(range(1, 11)), max_new_tokens=4)      # 1 block
    big = eng.submit(list(range(1, 11)), max_new_tokens=60)       # 5 blocks: fits once the rider is gone
    eng._admit()
    assert [r for r, _ in eng.pending] == [rider]
    assert eng.waiting == [big]
