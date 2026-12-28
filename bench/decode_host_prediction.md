# Pre-registered prediction: a leaner host side for the graphed decode step

Written 2026-12-28, before any code for it exists. The measurement reports against this file.

Source: [`bench_decode_host_20261228T181250Z.json`](results/bench_decode_host_20261228T181250Z.json),
the default engine's graphed decode step at B=32 and B=128 (contexts about 200 tokens). It times
each piece of the step in the order `_decode_step` and `DecodeGraphs.__call__` run it.

| ms per step | B=32 | B=128 |
|---|---|---|
| graph replay, to sync | 17.45 | 21.70 |
| block-table rows (Python lists → tensor → copy) | 0.44 | 1.75 |
| per-row bookkeeping loop | 0.17 | 0.77 |
| sample + two `.tolist()` syncs | 0.22 | 0.55 |
| seq_lens/token inputs + `torch.cat` of last tokens | 0.14 | 0.31 |
| whole step | 18.43 | 25.20 |

**Changes.**
1. Fill the block table into a preallocated pinned host buffer through its NumPy view, one slice
   per row, then copy it to the GPU in one non-blocking copy.
2. Keep each row's last token as a Python int, and build the step's token input as one small
   tensor. This drops the `torch.cat` and the 128 per-row tensor slices.
3. Read the sampled ids and logprobs back with one `.tolist()` sync, not two.

**Model.** Each change removes most of its piece:
- block-table rows go to about 0.10 ms (B=32) and 0.25 ms (B=128);
- the bookkeeping loop keeps about half its time (appends and the EOS check stay);
- `torch.cat` goes away, offset by one small tensor build;
- the second sync saves about a third of the sample piece.

The high end of the range removes the block-table, bookkeeping and `torch.cat` pieces fully and
half of the sample piece (its GPU kernel stays). The low end is half the point estimate. Saved time per step × decode share of the run (80% at B=32, 65% at B=128, from
`bench_vllm_20261227T062955Z.json`) gives the tok/s change.

| | saved per decode step | tok/s change |
|---|---|---|
| B=32 | 0.50 ms (0.25-0.77) | **+2.2% (+1.1 to +3.3%)** |
| B=128 | 2.1 ms (1.05-2.93) | **+5.4% (+2.7 to +7.6%)** |

**What would falsify it.**
- The decode_host breakdown after the change shows the block-table piece above 0.4 ms at B=128.
- The tok/s change, new against old in the same round, falls outside its range.
- Greedy output changes. It must not: the GPU work is identical.
