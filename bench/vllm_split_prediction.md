# Pre-registered prediction: the split engine against vLLM

Written 2026-12-30, before the round. The round puts the default engine, the split engine
(`paged_kernel_graphs_packed_gqa_rule_mixed`: `mixed_budget=256`, the min_admit rule) and vLLM
0.35.0 shipped and matched in one file, at B=32 and B=128 (closed loop, 1000 Dolly prompts, 3 reps,
plus a prefill-only pass). An earlier attempt on Dec 29 was cancelled mid-run and left no file. Its
log is not used here.

**Sources**, all committed: the engine numbers come from the 3b round
([bench_split_20261229T233634Z.json](results/bench_split_20261229T233634Z.json)); the vLLM numbers
from the last full vLLM round ([bench_vllm_20261227T062955Z.json](results/bench_vllm_20261227T062955Z.json)).

| tok/s | B=32 | B=128 |
|---|---|---|
| default engine (3b round) | 1,322 | 3,153 |
| split engine, rule (3b round) | 1,438 | 3,533 |
| vLLM shipped (Dec 27) | 1,725 | 3,532 |
| vLLM matched (Dec 27) | 1,666 | 3,635 |

**Range.** These are ratios across rounds, so the range is set by round-to-round drift:
- vLLM shipped moved 2.7% between the Dec 25 and Dec 27 rounds.
- The engine's default moved 1.3-4.7% between rounds, from the Dec 27 vLLM round to the 3b round,
  across the lean-host change.
- The split engine's within-round spread is 0.8-1.3 points.

That gives ±4 points on each ratio.

**Prediction:**

| | B=32 | B=128 |
|---|---|---|
| default ÷ vLLM shipped | 77% (73-81%) | 89% (85-93%) |
| default ÷ vLLM matched | 79% (75-83%) | 87% (83-91%) |
| split ÷ vLLM shipped | 83% (79-87%) | 100% (96-104%) |
| split ÷ vLLM matched | 86% (82-90%) | 97% (93-101%) |
| split ÷ default, same round | +8.8% (+7.5 to +10.1) | +12.1% (+10.8 to +13.4) |

The last row re-measures 3b's result in a new round, with the 3b round's mean ± 1 std as its range.

**Falsifiers:**
- The split engine's output tokens differ from vLLM's by more than 2%. Then the throughput
  comparison isn't like for like, and I'd force both to 128 tokens.
- Split ÷ default falls outside its range. That would point to drift between rounds, not engine
  efficiency, and I'd report it as such.

**Budget:** smoke about 8 GPU-min, round about 25 GPU-min, within the 35 allotted.
