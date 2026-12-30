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

## Result (2026-12-30): every ratio inside its range

The round ran in 27.4 GPU-min, detached, from a clean tree at 0e888d8
([round](results/bench_vllm_20261230T201758Z.json)). Each side was written as it finished:
[engine](results/bench_vllm_part_engine_20261230T200253Z.json),
[shipped](results/bench_vllm_part_vllm_shipped_20261230T201029Z.json),
[matched](results/bench_vllm_part_vllm_matched_20261230T201758Z.json).
[The smoke](results/bench_smoke_vllm_20261230T052543Z.json) took 10.6 more GPU-min, about 38 in all.

| | predicted | measured (mean; per rep) |
|---|---|---|
| default ÷ shipped, B=32 / B=128 | 77% (73-81) / 89% (85-93) | 77% (76.5-78.3) / 90% (89.1-90.2) |
| default ÷ matched | 79% (75-83) / 87% (83-91) | 78% / 89% |
| split ÷ shipped | 83% (79-87) / 100% (96-104) | **85%** (83.3-85.8) / **101%** (100.7-102.1) |
| split ÷ matched | 86% (82-90) / 97% (93-101) | 85% / 101% (99.4-102.2), at the range's top |
| split ÷ default, same round | +8.8% (+7.5 to +10.1) / +12.1% (+10.8 to +13.4) | +9.1% / +13.1% |

Output tokens: the split engine produced 84,600 and 83,869, against vLLM shipped's 83,810 and
83,775 (within 0.9%), so the falsifier did not fire. vLLM shipped ran 0.5% faster at B=32 and
0.4% faster at B=128 than on Dec 27, and the default 3.1% and 5.6% faster (the lean host side
plus host drift).
