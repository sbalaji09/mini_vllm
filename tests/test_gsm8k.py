"""GSM8K parser, reward, data and eval plumbing (CPU)."""
import pytest

import gsm8k
from gsm8k import strict_answer, lenient_answer, reward


@pytest.mark.parametrize("text, want", [
    ("step\n#### 18", "18"),
    ("step\n#### 18\n\n  \n", "18"),            # trailing blank lines don't count as the last line
    ("####18", "18"),
    ("#### 1,234", "1234"),
    ("#### -7", "-7"),
    ("#### +7", "7"),
    ("#### $5", "5"),
    ("#### -$5", "-5"),
    ("#### 18.0", "18"),
    ("#### 18.50", "18.5"),
    ("#### 0.0", "0"),
    ("#### -0", "0"),
    ("#### 18   ", "18"),
])
def test_strict_accepts(text, want):
    assert strict_answer(text) == want


@pytest.mark.parametrize("text", [
    "",
    "   \n",
    "The answer is 18",
    "#### 18\nHope that helps!",               # marker not on the last line
    "#### 18 dollars",
    "#### abc",
    "#### ",
    "#### 18.",
    "answer: #### 18",
    "#### 18 #### 19",
    "####\n18",
])
def test_strict_rejects(text):
    assert strict_answer(text) is None


def test_lenient_takes_last_number_anywhere():
    assert lenient_answer("3 apples then 18.0 left.") == "18"
    assert lenient_answer("#### 18\nthanks, 2 times") == "2"
    assert lenient_answer("total $1,200 now") == "1200"
    assert lenient_answer("it is -4") == "-4"
    assert lenient_answer("no numbers") is None


def test_reward():
    assert reward("work\n#### 18", "18") == 1.0
    assert reward("work\n#### 18.00", "18") == 1.0
    assert reward("work\n#### $1,234", "1234") == 1.0
    assert reward("work\n#### 18", "18.0") == 1.0           # gold is normalized too
    assert reward("work\n#### 19", "18") == 0.0
    assert reward("the answer is 18", "18") == 0.0      # right number, no format
    assert reward("#### 18\nok", "18") == 0.0


def test_gold_parses_back():
    for split, n in (("train", 7473), ("test", 1319)):
        rows = gsm8k.load(split)
        assert len(rows) == n
        for r in rows[:50] + rows[-50:]:
            assert strict_answer(f"x\n#### {r['answer']}") == gsm8k._normalize(r["answer"])
            assert reward(f"x\n#### {r['answer']}", r["answer"]) == 1.0
    assert gsm8k.load("train")[0]["answer"] == "72"      # Natalia's clips


def test_eval_ids():
    ids = gsm8k.EVAL_IDS
    assert len(ids) == len(set(ids)) == 500
    assert all(0 <= i < 1319 for i in ids)
    assert ids[:8] == [0, 2, 3, 4, 6, 8, 9, 15]          # pins the seed and sampling call
    es = gsm8k.eval_set()
    assert [p["id"] for p in es] == ids
    assert es[0]["answer"] == gsm8k.load("test")[0]["answer"]


def test_messages():
    m = gsm8k.messages("Q?")
    assert [x["role"] for x in m] == ["system", "user"] and m[1]["content"] == "Q?"
    assert "####" in m[0]["content"]


def test_evaluate_smoke():
    from paged_kernel_engine import PagedKernelEngine, SERIAL_EAGER
    problems = gsm8k.eval_set()[:2]
    out = gsm8k.evaluate(PagedKernelEngine(max_batch_size=2, num_blocks=64, **SERIAL_EAGER),
                         problems, max_new_tokens=8)
    assert out["n"] == 2 and len(out["records"]) == 2
    assert [r["id"] for r in out["records"]] == [p["id"] for p in problems]
    for r in out["records"]:
        assert 1 <= r["tokens"] <= 8 and r["gold"] and isinstance(r["output"], str)
    assert out["mean_output_tokens"] == sum(r["tokens"] for r in out["records"]) / 2
    assert out["hit_cap"] == sum(r["tokens"] == 8 for r in out["records"])
    assert out["strict_acc"] == 0.0 and out["format_rate"] == 0.0   # 8 tokens can't reach "####"


def test_evaluate_scores_outputs():
    from types import SimpleNamespace
    from engine import tok

    class Stub:
        outs = ["so\n#### 18", "it is 7", "#### 5\nbye"]

        def submit(self, msgs, max_new_tokens, temperature):
            assert temperature == 0.0
            return SimpleNamespace(output_ids=tok.encode(self.outs.pop(0)))

        def run(self):
            pass

    problems = [{"question": "a", "answer": "18"}, {"question": "b", "answer": "7"},
                {"question": "c", "answer": "5"}]
    out = gsm8k.evaluate(Stub(), problems, max_new_tokens=5)   # outputs are 6, 4, 5 tokens
    assert [r["strict"] for r in out["records"]] == [1.0, 0.0, 0.0]
    assert [r["lenient"] for r in out["records"]] == [1.0, 1.0, 1.0]
    assert out["strict_acc"] == 1 / 3 and out["lenient_acc"] == 1.0
    assert out["format_rate"] == 1 / 3
    assert [r["hit_cap"] for r in out["records"]] == [True, False, True]
