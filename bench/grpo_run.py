"""
GRPO on GSM8K, rollouts through PagedKernelEngine, on one GPU. Driven by
`modal run bench/modal_run.py --job grpo` (or smoke_grpo); returns a JSON-able dict.

Each step: sample `group` answers for each of `n_prompts` train problems at T=1, score them
(gsm8k.reward: strict '#### n' format, exact number), normalize advantages within each group,
take one optimizer step (grpo.train_step), and merge the LoRA update into the weights the
engine samples with. Greedy held-out eval on gsm8k.eval_set() at step 0 and every eval_every
steps. Every step is checkpointed to ckpt_dir, so a restarted container resumes where it stopped.
"""
import os, random, time

import torch

# Rollouts sample at this temperature and the loss recomputes logprobs at it: they must match,
# or the ratio exp(trainer - engine) is off before any update.
TEMPERATURE = 1.0


def _ckpt_path(ckpt_dir):
    return os.path.join(ckpt_dir, "state.pt") if ckpt_dir else None


def run(steps=60, n_prompts=32, group=8, cap=512, lr=2e-5, rank=32, alpha=32, clip=0.2,
        eval_every=10, eval_n=None, B=128, max_tokens=4096, seed=0, ckpt_dir=None, commit=None):
    import engine as E
    import grpo, gsm8k
    from kv_cache import BLOCK_SIZE
    from paged_kernel_engine import PagedKernelEngine
    config = {k: v for k, v in locals().items() if k not in ("E", "grpo", "gsm8k", "BLOCK_SIZE",
                                                            "PagedKernelEngine", "commit")}

    train = gsm8k.load("train")
    random.Random(seed).shuffle(train)
    evalset = gsm8k.eval_set()[:eval_n]
    longest = max(len(E.tok(E.tok.apply_chat_template(gsm8k.messages(p["question"]), add_generation_prompt=True,
                                                      tokenize=False))["input_ids"]) for p in train + evalset)
    # admission reserves prompt + cap per sequence; size the pool so B such sequences fit
    num_blocks = B * -(-(longest + cap) // BLOCK_SIZE) + 2
    config.update(longest_prompt=longest, num_blocks=num_blocks)

    model = E.model
    # built before the LoRA: every weight write, including a resume's load(), checks it is idle
    engine = PagedKernelEngine(max_batch_size=B, num_blocks=num_blocks)
    lora = grpo.LoRA(model, rank=rank, alpha=alpha, seed=seed, engine=engine)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(lora.params(), lr=lr, weight_decay=0.0)
    log, evals, start, loop_s = [], [], 0, 0.0
    path = _ckpt_path(ckpt_dir)

    def evaluate(step):
        t = time.perf_counter()
        ev = gsm8k.evaluate(engine, evalset, max_new_tokens=cap)
        ev.update(step=step, eval_s=time.perf_counter() - t)
        if step not in (0, steps):
            ev.pop("records")          # keep per-problem outputs only for the first and last eval
        evals.append(ev)
        print(f"eval step {step}: strict {ev['strict_acc']:.3f} lenient {ev['lenient_acc']:.3f} "
              f"format {ev['format_rate']:.3f}", flush=True)

    try:
        # inside the try: load() merges into the shared model, and the finally puts it back
        if path and os.path.exists(path):
            st = torch.load(path, weights_only=False)
            lora.load(st["lora"])
            opt.load_state_dict(st["opt"])
            log, evals, start, loop_s = st["log"], st["evals"], st["step"], st["loop_s"]
        t_start = time.perf_counter() - loop_s   # time this run has spent in the loop, across containers
        for step in range(start, steps + 1):
            if (step % eval_every == 0 or step == steps) and not any(e["step"] == step for e in evals):
                evaluate(step)
            if step == steps:
                break
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            problems = [train[(step * n_prompts + i) % len(train)] for i in range(n_prompts)]
            t0 = time.perf_counter()
            groups = [engine.submit_group(gsm8k.messages(p["question"]), group, max_new_tokens=cap,
                                          temperature=TEMPERATURE, seed=(seed * 1_000_003 + step) * 1_000_003 + i)
                      for i, p in enumerate(problems)]
            engine.run()
            t1 = time.perf_counter()
            rewards = torch.tensor([[gsm8k.reward(E.tok.decode(r.output_ids, skip_special_tokens=True), p["answer"])
                                     for r in g] for g, p in zip(groups, problems)])
            adv = grpo.group_advantages(rewards)
            samples = [{"prompt_ids": r.prompt_ids, "output_ids": r.output_ids, "logprobs": r.logprobs,
                        "adv": adv[i, j].item()} for i, g in enumerate(groups) for j, r in enumerate(g)]
            stats = grpo.train_step(model, lora, opt, samples, temperature=TEMPERATURE, clip=clip, max_tokens=max_tokens)
            t2 = time.perf_counter()
            lens = [len(r.output_ids) for g in groups for r in g]
            stats.update(step=step, reward_mean=rewards.mean().item(),
                         groups_all_same=int((rewards.std(1) == 0).sum()), mean_output_tokens=sum(lens) / len(lens),
                         hit_cap=sum(n >= cap for n in lens), rollout_s=t1 - t0, train_s=t2 - t1,
                         rollout_tokens=sum(lens),
                         peak_gpu_mb=torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else None)
            log.append(stats)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()}, flush=True)
            if path:
                os.makedirs(ckpt_dir, exist_ok=True)
                torch.save({"lora": lora.state(), "opt": opt.state_dict(), "log": log, "evals": evals,
                            "step": step + 1, "loop_s": time.perf_counter() - t_start}, path + ".tmp")
                os.replace(path + ".tmp", path)
                if commit:
                    commit()
    finally:
        # On an error the engine still holds that rollout's requests. It is abandoned with the
        # error, so drop them; then put the shared model's base weights back for whatever runs
        # next in this process. The original exception propagates.
        engine.waiting.clear()
        for r, _ in engine.pending:
            r.table.free_all()   # pending prompts hold the blocks admission reserved for them
        engine.pending.clear()
        engine.running.clear()
        lora.restore()
    # loop_s spans every container that worked on this run; resumed_from > 0 means this
    # container picked up a checkpoint, so its own container time undercounts the run
    return {"config": config, "log": log, "evals": evals, "resumed_from": start,
            "loop_s": time.perf_counter() - t_start}
