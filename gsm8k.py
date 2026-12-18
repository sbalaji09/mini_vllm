"""GSM8K data, strict-format reward and greedy eval for the GRPO loop.

Data comes from bench/make_prompts.py (pinned openai/grade-school-math commit): jsonl rows of
{"question", "answer"} where answer is the gold final number.
"""
import json
import os
import random
import re
from decimal import Decimal

PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "prompts")
FILES = {"train": "gsm8k_train.jsonl", "test": "gsm8k_test_gold.jsonl"}

EVAL_SEED, EVAL_N, TEST_SIZE = 0, 500, 1319
EVAL_IDS = sorted(random.Random(EVAL_SEED).sample(range(TEST_SIZE), EVAL_N))

SYSTEM_PROMPT = (
    "Solve the math problem. Reason step by step, then finish with a final line of exactly "
    "'#### <number>', where <number> is the final numeric answer with no units or other text. "
    "Example final line: #### 42"
)

_NUM = r"[-+]?\$?\d[\d,]*(?:\.\d+)?"
_STRICT = re.compile(rf"####\s*({_NUM})\s*")
_ANY_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def load(split):
    with open(os.path.join(PROMPTS, FILES[split])) as f:
        return [json.loads(line) for line in f]


def eval_set():
    test = load("test")
    return [{"id": i, **test[i]} for i in EVAL_IDS]


def messages(question):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def _normalize(num):
    d = Decimal(num.replace(",", "").replace("$", ""))
    d = d.normalize() if d else Decimal(0)
    return format(d, "f")


def strict_answer(text):
    lines = [l for l in text.splitlines() if l.strip()]
    m = _STRICT.fullmatch(lines[-1].strip()) if lines else None
    return _normalize(m.group(1)) if m else None


def lenient_answer(text):
    nums = _ANY_NUM.findall(text)
    return _normalize(nums[-1]) if nums else None


def reward(text, gold):
    got = strict_answer(text)
    return 1.0 if got is not None and got == _normalize(gold) else 0.0


def evaluate(engine, problems, max_new_tokens=512):
    """Greedy-decodes every problem through a PagedKernelEngine and scores the outputs."""
    from engine import tok
    reqs = [engine.submit(messages(p["question"]), max_new_tokens=max_new_tokens, temperature=0.0)
            for p in problems]
    engine.run()
    records = []
    for i, (p, r) in enumerate(zip(problems, reqs)):
        text = tok.decode(r.output_ids, skip_special_tokens=True)
        gold = _normalize(p["answer"])
        records.append({"id": p.get("id", i), "output": text, "gold": gold,
                        "strict": reward(text, gold), "lenient": float(lenient_answer(text) == gold),
                        "formatted": strict_answer(text) is not None,
                        "tokens": len(r.output_ids), "hit_cap": len(r.output_ids) >= max_new_tokens})
    n = len(records)
    return {"n": n,
            "strict_acc": sum(r["strict"] for r in records) / n,
            "lenient_acc": sum(r["lenient"] for r in records) / n,
            "format_rate": sum(r["formatted"] for r in records) / n,
            "mean_output_tokens": sum(r["tokens"] for r in records) / n,
            "hit_cap": sum(r["hit_cap"] for r in records),
            "records": records}
