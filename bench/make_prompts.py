"""
Build the benchmark prompt files from pinned public sources with a fixed seed.

    python bench/make_prompts.py

Writes bench/prompts/<name>.jsonl (one {"prompt": ...} per line) and
bench/prompts/<name>.meta.json (source URL, source sha256, seed, filters).
Rerunning reproduces the same files byte-for-byte as long as the source sha256 matches.
"""
import hashlib, json, os, random, ssl, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "prompts")
N, SEED, MAX_PROMPT_TOKENS = 1000, 0, 1024

SOURCES = {
    # MIT license. The RL phase trains on GSM8K, so this is the workload it will see.
    "gsm8k_test": "https://raw.githubusercontent.com/openai/grade-school-math/"
                  "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
    # CC BY-SA 3.0 (Databricks). Human-written instructions mixing one-word answers with long
    # generations, the closest real stand-in for the original hand-written mixed workload.
    "dolly15k": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
                "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
}

# RL data: question + gold final number from the same pinned commit (train for GRPO, test for eval).
_GSM8K = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/"
GSM8K_GOLD = {"gsm8k_train": _GSM8K + "train.jsonl", "gsm8k_test_gold": _GSM8K + "test.jsonl"}


def fetch(url):
    import certifi
    ctx = ssl.create_default_context(cafile=certifi.where())
    return urllib.request.urlopen(url, timeout=120, context=ctx).read()


def build_gsm8k_gold():
    for name, url in GSM8K_GOLD.items():
        raw = fetch(url)
        rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
            for r in rows:
                gold = r["answer"].split("####")[-1].strip().replace(",", "")
                f.write(json.dumps({"question": r["question"], "answer": gold}) + "\n")
        with open(os.path.join(OUT, f"{name}.meta.json"), "w") as f:
            json.dump({"source_url": url, "source_sha256": hashlib.sha256(raw).hexdigest(),
                       "source_rows": len(rows), "answer": "text after '####', commas removed"}, f, indent=2)


def to_prompt(name, row):
    if name == "gsm8k_test":
        return row["question"]
    ctx = row.get("context") or ""
    return row["instruction"] + (f"\n\n{ctx}" if ctx else "")


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    os.makedirs(OUT, exist_ok=True)
    build_gsm8k_gold()
    for name, url in SOURCES.items():
        # certifi's CA bundle: python.org builds on macOS ship without system certs.
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
        raw = urllib.request.urlopen(url, timeout=120, context=ctx).read()
        rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        prompts = [to_prompt(name, r) for r in rows]

        def n_tokens(p):
            text = tok.apply_chat_template([{"role": "user", "content": p}],
                                           add_generation_prompt=True, tokenize=False)
            return len(tok(text)["input_ids"])

        kept = [p for p in prompts if n_tokens(p) <= MAX_PROMPT_TOKENS]
        sample = random.Random(SEED).sample(kept, N)
        with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
            for p in sample:
                f.write(json.dumps({"prompt": p}) + "\n")
        lens = sorted(n_tokens(p) for p in sample)
        meta = {
            "source_url": url, "source_sha256": hashlib.sha256(raw).hexdigest(),
            "source_rows": len(rows), "kept_after_filter": len(kept),
            "filter": f"chat-templated prompt <= {MAX_PROMPT_TOKENS} tokens (Qwen2.5 tokenizer)",
            "sample": f"random.Random({SEED}).sample(kept, {N})", "n": N,
            "prompt_tokens": {"min": lens[0], "p50": lens[len(lens) // 2],
                              "max": lens[-1], "mean": round(sum(lens) / len(lens), 1)},
        }
        with open(os.path.join(OUT, f"{name}.meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(name, json.dumps(meta["prompt_tokens"]), file=sys.stderr)


if __name__ == "__main__":
    main()
