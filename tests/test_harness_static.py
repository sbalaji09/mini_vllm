"""The same-engine static baseline (ab_benchmark's "static" harness flag): a batch is admitted
only into an empty engine, so nothing joins until every row of the batch has finished."""
import ab_benchmark as ab

PROMPTS = [ab.LEGACY_WORKLOAD[i] for i in (0, 12, 1, 13, 2, 14, 3, 15, 4, 9)]   # short and long mixed


def _run(static, arrivals, min_admit=4):
    from paged_kernel_engine import PagedKernelEngine
    eng = PagedKernelEngine(max_batch_size=4, num_blocks=512, cuda_graphs=False,
                            prefill_batch_tokens=8192, min_admit=min_admit)
    recs, _ = ab.drive_continuous(eng, PROMPTS, arrivals, cap=12, static=static)
    return recs


def _joins_a_running_batch(recs):
    """Some request starts while an earlier-admitted one is still running."""
    return any(a["first"] < b["first"] < a["finish"] for a in recs for b in recs)


def test_static_admits_only_into_an_empty_engine():
    for arrivals in ([0.0] * len(PROMPTS), [0.05 * i for i in range(len(PROMPTS))]):
        recs = _run(True, arrivals)
        assert all(r["tokens"] >= 1 for r in recs)
        assert not _joins_a_running_batch(recs)
        assert len({r["first"] for r in recs}) >= len(PROMPTS) // 4   # at least one batch per 4 rows


def test_continuous_does_join_running_batches():
    # the property above must be able to fail: admitting into any freed slot joins running batches
    # (min_admit=1, so this doesn't hinge on how the last few prompts happen to divide into 4)
    assert _joins_a_running_batch(_run(False, [0.0] * len(PROMPTS), min_admit=1))
