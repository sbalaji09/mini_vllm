"""Why does K5's padded CUDA graph differ from eager by up to 0.125 in the logits
(tests/test_kernel_engine.py::test_cuda_graph_logits_vs_eager[6-k5]), where K3 measured 0.0?

    modal run bench/padding_drift_diag.py

steps_diag replays that test's 16 teacher-forced steps on three mirrored pools: eager with the 6
real rows, the CUDA graphs (8-row bucket), and eager with the graph's exact padding (8 rows, a
scratch-filled 128-wide table, token 0, length 1). Per step it records which pairs agree and, at
the first 6-vs-8 difference, the first layer whose attention input or output differs.
module_diag then hooks layer 26 at that step and finds the first module whose output for the
real rows differs although its input does not, and checks whether that depends on the padding
rows' values. Self-contained: Modal re-imports this file in the container.
"""
import os

import modal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = modal.App("mini-vllm-padding-drift")
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install_from_pyproject(f"{ROOT}/pyproject.toml", optional_dependencies=["test"])
         .add_local_dir(ROOT, "/root/mini_vllm", ignore=[".venv", ".git", "**/__pycache__", "bench/results", ".pytest_cache"]))
hf_cache = modal.Volume.from_name("mini-vllm-hf-cache", create_if_missing=True)


@app.function(gpu="L4", image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=900, retries=0)
def steps_diag(kernel="k5"):
    import json, sys, torch
    sys.path.insert(0, "/root/mini_vllm")
    import paged_kernel_engine as pke
    from engine import tok
    attn = {"k3": pke.paged_decode_batched, "k5": pke.paged_decode_gqa}[kernel]
    with open("/root/mini_vllm/bench/prompts/dolly15k.jsonl") as f:
        prompts = [json.loads(l)["prompt"] for _, l in zip(range(6), f)]
    pools = [pke._new_pool(num_blocks=512) for _ in range(3)]
    graphs = pke.DecodeGraphs(pools[1], max_batch=8, max_seq_len=2048, attn=attn)
    pools[0].allocator.allocate()
    scratch2 = pools[2].allocator.allocate()
    assert scratch2 == graphs.scratch
    tables, toks = [[], [], []], []
    with torch.no_grad():
        for p in prompts:
            ids = tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False), return_tensors="pt")["input_ids"].cuda()
            out = pke.model(input_ids=ids, use_cache=True)
            for s in range(3):
                tables[s].append(pke.scatter_prompt(pools[s], out.past_key_values))
            toks.append(out.logits[:, -1].argmax(-1, keepdim=True))
        last = torch.cat(toks)
        steps = []
        first = None
        for step in range(16):
            for s in range(3):
                for t in tables[s]:
                    assert t.append_token()
            kv_same = all(torch.equal(pools[0].k_pool[l][b], pools[2].k_pool[l][b]) and torch.equal(pools[0].k_pool[l][b], pools[1].k_pool[l][b])
                          for l in range(28) for t in tables[0] for b in t.block_ids)
            rec = {"six": [], "pad": []}
            def spy(tag):
                def f(q, kp, vp, bt, sl, nkv, scale):
                    o = attn(q, kp, vp, bt, sl, nkv, scale)
                    rec[tag].append((q.clone(), o.clone()))
                    return o
                return f
            sl6 = torch.tensor([t.length for t in tables[0]], dtype=torch.int32, device="cuda")
            e = pke._decode_forward(pools[0], last, sl6, pke._block_tables_tensor(tables[0]), spy("six")).float()
            g = graphs(last[:, 0].tolist(), tables[1]).float()
            rows = [t.block_ids + [graphs.scratch] * (graphs.max_blocks - len(t.block_ids)) for t in tables[2]] + [[graphs.scratch] * graphs.max_blocks] * 2
            bt8 = torch.tensor(rows, dtype=torch.int32, device="cuda")
            sl8 = torch.tensor([t.length for t in tables[2]] + [1, 1], dtype=torch.int32, device="cuda")
            last8 = torch.cat([last, torch.zeros(2, 1, dtype=torch.long, device="cuda")])
            p2 = pke._decode_forward(pools[2], last8, sl8, bt8, spy("pad"))[:6].float()
            row = {"step": step, "kv_real_blocks_equal_before_step": kv_same,
                   "eager6_eq_graph": bool(torch.equal(e, g)), "pad_eq_graph": bool(torch.equal(p2, g)),
                   "eager6_eq_pad": bool(torch.equal(e, p2)), "max_abs_eager6_graph": (e - g).abs().max().item(),
                   "lengths": [t.length for t in tables[0]]}
            if not row["eager6_eq_pad"] and first is None:
                lq = next((i for i, ((qa, _), (qb, _)) in enumerate(zip(rec["six"], rec["pad"])) if not torch.equal(qa, qb[:6])), None)
                lo = next((i for i, ((_, oa), (_, ob)) in enumerate(zip(rec["six"], rec["pad"])) if not torch.equal(oa, ob[:6])), None)
                # at the first layer whose attention output differs with identical q: rerun the kernel alone on
                # that layer's inputs, 6-row narrow table vs 8-row padded table, to see if the kernel alone differs
                first = {"step": step, "first_layer_q_differs": lq, "first_layer_attn_out_differs": lo}
                if lo is not None and (lq is None or lo < lq):
                    qa = rec["six"][lo][0]; qb = rec["pad"][lo][0]
                    rows_diff = [r for r in range(6) if not torch.equal(rec["six"][lo][1][r], rec["pad"][lo][1][r])]
                    first["rows_whose_attn_out_differs"] = rows_diff
                    first["seq_lens"] = sl6.tolist()
                    first["eager_table_width"] = pke._block_tables_tensor(tables[0]).shape[1]
                    oa = attn(qa, pools[0].k_pool[lo], pools[0].v_pool[lo], pke._block_tables_tensor(tables[0]), sl6, 2, pke.SCALE)
                    ob = attn(qb, pools[2].k_pool[lo], pools[2].v_pool[lo], bt8, sl8, 2, pke.SCALE)[:6]
                    first["kernel_alone_differs"] = not torch.equal(oa, ob)
                    # same q, same pool (pool 0), only the table and grid differ
                    bt0w = torch.zeros(6, 128, dtype=torch.int32, device="cuda"); bt0w[:, :first["eager_table_width"]] = pke._block_tables_tensor(tables[0])
                    oc = attn(qa, pools[0].k_pool[lo], pools[0].v_pool[lo], bt0w, sl6, 2, pke.SCALE)
                    first["pool0_narrow_vs_wide_table_differs"] = not torch.equal(oa, oc)
                    od = attn(qa.contiguous(), pools[0].k_pool[lo], pools[0].v_pool[lo], pke._block_tables_tensor(tables[0]).contiguous(), sl6, 2, pke.SCALE)
                    first["same_call_twice_differs"] = not torch.equal(oa, od)
                    first["q_strides"] = [list(qa.stride()), list(qb[:6].stride())]
            steps.append(row)
            last = e.argmax(-1, keepdim=True)
    return {"kernel": kernel, "steps": steps, "first_eager6_pad_difference": first}


@app.function(gpu="L4", image=image, volumes={"/root/.cache/huggingface": hf_cache}, timeout=900, retries=0)
def module_diag():
    import json, sys, torch
    sys.path.insert(0, "/root/mini_vllm")
    import paged_kernel_engine as pke
    from engine import tok
    attn = pke.paged_decode_gqa
    with open("/root/mini_vllm/bench/prompts/dolly15k.jsonl") as f:
        prompts = [json.loads(l)["prompt"] for _, l in zip(range(6), f)]
    pools = [pke._new_pool(num_blocks=512) for _ in range(2)]
    pools[0].allocator.allocate(); scratch = pools[1].allocator.allocate()
    tables, toks = [[], []], []
    L = pke.layers[26]
    mods = {"o_proj": L.self_attn.o_proj, "post_attention_layernorm": L.post_attention_layernorm,
            "gate_proj": L.mlp.gate_proj, "up_proj": L.mlp.up_proj, "down_proj": L.mlp.down_proj}
    rec = {}
    def hook(name):
        def f(m, inp, out):
            rec.setdefault(name, []).append((inp[0].detach().clone(), out.detach().clone()))
        return f
    out = {}
    with torch.no_grad():
        for p in prompts:
            ids = tok(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False), return_tensors="pt")["input_ids"].cuda()
            o = pke.model(input_ids=ids, use_cache=True)
            for s in range(2):
                tables[s].append(pke.scatter_prompt(pools[s], o.past_key_values))
            toks.append(o.logits[:, -1].argmax(-1, keepdim=True))
        last = torch.cat(toks)
        for step in range(3):
            for s in range(2):
                for t in tables[s]:
                    assert t.append_token()
            hs = []
            if step == 2:
                hs = [m.register_forward_hook(hook(n)) for n, m in mods.items()]
            sl6 = torch.tensor([t.length for t in tables[0]], dtype=torch.int32, device="cuda")
            e = pke._decode_forward(pools[0], last, sl6, pke._block_tables_tensor(tables[0]), attn)
            rows = [t.block_ids + [scratch] * (128 - len(t.block_ids)) for t in tables[1]] + [[scratch] * 128] * 2
            bt8 = torch.tensor(rows, dtype=torch.int32, device="cuda")
            sl8 = torch.tensor([t.length for t in tables[1]] + [1, 1], dtype=torch.int32, device="cuda")
            last8 = torch.cat([last, torch.zeros(2, 1, dtype=torch.long, device="cuda")])
            p = pke._decode_forward(pools[1], last8, sl8, bt8, attn)[:6]
            for h in hs:
                h.remove()
            last = e.argmax(-1, keepdim=True)
        # each module at step 2: calls [0] (6-row run) and [1] (8-row run)
        for n in mods:
            (i6, o6), (i8, o8) = rec[n][0], rec[n][1]
            r = {"input_real_rows_equal": bool(torch.equal(i6, i8[:6])), "output_real_rows_equal": bool(torch.equal(o6, o8[:6])),
                 "max_abs_out": (o6.float() - o8[:6].float()).abs().max().item(), "shape6": list(i6.shape), "shape8": list(i8.shape),
                 "pad_rows_finite": bool(torch.isfinite(i8[6:].float()).all())}
            if r["input_real_rows_equal"] and not r["output_real_rows_equal"]:
                m = mods[n]
                x6 = i6.contiguous(); x8 = i8.contiguous()
                r["rerun_6_vs_8_differs"] = not torch.equal(m(x6), m(x8)[:6])
                z = x8.clone(); z[6:] = 0
                r["8_rows_zero_padding_vs_6_differs"] = not torch.equal(m(x6), m(z)[:6])
                r["8_rows_this_padding_vs_zero_padding_differs"] = not torch.equal(m(x8)[:6], m(z)[:6])
                rnd = x8.clone(); rnd[6:] = torch.randn_like(rnd[6:])
                r["8_rows_random_padding_vs_this_padding_differs"] = not torch.equal(m(x8)[:6], m(rnd)[:6])
                r["pad_row_absmax"] = x8[6:].float().abs().max().item()
                r["real_row_absmax"] = x8[:6].float().abs().max().item()
                r["same_call_twice_differs"] = not torch.equal(m(x8), m(x8))
            out[n] = r
    return out


@app.local_entrypoint()
def main():
    import json, sys
    sys.path.insert(0, os.path.join(ROOT, "bench"))
    from results_io import write_result
    out = {"steps": {k: steps_diag.remote(k) for k in ("k5", "k3")}, "layer26_modules_k5": module_diag.remote()}
    print(json.dumps({k: v["first_eager6_pad_difference"] for k, v in out["steps"].items()}, indent=1))
    print(json.dumps(out["layer26_modules_k5"], indent=1))
    print("wrote", write_result("bench_padding_drift", out))
