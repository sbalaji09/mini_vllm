"""
Phase 4 TIER 2 (Route 2) — generate through the Triton PagedAttention kernel.

We OWN the decode forward: reuse the model's submodules (projections, RoPE, norms,
MLP) but replace attention with a Triton paged kernel reading our PagedKVCache pool: K5
(paged_decode_gqa, the default) or K3 (paged_decode_batched). decode_logits and DecodeGraphs
take the kernel as attn; None means K3. Prefill stays model(...) + scatter (Phase 2B).

Verify (T2a here): a single custom decode step must match the model's own decode
logits. Run on Modal: modal run bench/modal_tier2.py
"""
import itertools
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from engine import model, tok, DEVICE, left_padded_batch, packed_batch
from kv_cache import BLOCK_SIZE, PagedKVCache, last_token_slots

cfg = model.config
N_LAYERS = cfg.num_hidden_layers
N_Q = cfg.num_attention_heads
N_KV = cfg.num_key_value_heads
HEAD_DIM = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
SCALE = HEAD_DIM ** -0.5
# The model ends a turn with <|im_end|> (151645) but also emits <|endoftext|> (151643); both
# stop. Ints read once: tok.eos_token_id is a tokenizer lookup on every access in transformers 5.x.
_eos = model.generation_config.eos_token_id
EOS_IDS = frozenset(int(t) for t in (_eos if isinstance(_eos, list) else [_eos]))

# the model's own submodules — we reuse these, only attention is replaced
_m = model.model
layers, embed, final_norm, rotary, lm_head = _m.layers, _m.embed_tokens, _m.norm, _m.rotary_emb, model.lm_head


def _paged_decode_torch(q, k_pool, v_pool, block_tables, seq_lens, n_kv_heads, scale):
    """Same contract as the Triton kernel, in plain torch. Triton has no CPU backend; this
    lets the engine's scheduling, stopping and sampling logic run in CPU tests."""
    R, n_q, d = q.shape
    out = torch.empty_like(q)
    for r in range(R):
        L = int(seq_lens[r])
        ids = block_tables[r, :-(-L // BLOCK_SIZE)].long()
        k = k_pool[ids].permute(1, 0, 2, 3).reshape(n_kv_heads, -1, d)[:, :L].repeat_interleave(n_q // n_kv_heads, 0)
        v = v_pool[ids].permute(1, 0, 2, 3).reshape(n_kv_heads, -1, d)[:, :L].repeat_interleave(n_q // n_kv_heads, 0)
        p = torch.softmax(torch.einsum("hd,hld->hl", q[r].float(), k.float()) * scale, -1)
        out[r] = torch.einsum("hl,hld->hd", p, v.float()).to(q.dtype)
    return out


def _paged_prefill_torch(q, k_pool, v_pool, block_tables, q_start, q_len, q_off, n_kv_heads, scale):
    """Same contract as paged_attention.paged_prefill_gqa (K6), in plain torch, for CPU runs: each
    segment's queries attend causally to its sequence's K/V in the pool up to their own position."""
    T, n_q, d = q.shape
    out = torch.zeros_like(q)
    for s in range(block_tables.shape[0]):
        start, n, o0 = int(q_start[s]), int(q_len[s]), int(q_off[s])
        if not n:
            continue
        L = start + n
        ids = block_tables[s, :-(-L // BLOCK_SIZE)].long()
        k = k_pool[ids].permute(1, 0, 2, 3).reshape(n_kv_heads, -1, d)[:, :L].repeat_interleave(n_q // n_kv_heads, 0)
        v = v_pool[ids].permute(1, 0, 2, 3).reshape(n_kv_heads, -1, d)[:, :L].repeat_interleave(n_q // n_kv_heads, 0)
        scores = torch.einsum("thd,hld->htl", q[o0:o0 + n].float(), k.float()) * scale
        causal = torch.arange(L)[None, :] <= (start + torch.arange(n))[:, None]       # [n, L]
        p = torch.softmax(scores.masked_fill(~causal[None], float("-inf")), -1)
        out[o0:o0 + n] = torch.einsum("htl,hld->thd", p, v.float()).to(q.dtype)
    return out


def _argmax_logprob_torch(logits):
    """Same contract as paged_attention.argmax_logprob, in plain torch, for CPU runs."""
    ids = logits.argmax(-1)
    return ids, torch.log_softmax(logits.float(), dim=-1).gather(1, ids[:, None]).squeeze(1)


if DEVICE == "cuda":
    from paged_attention import argmax_logprob, paged_decode_batched, paged_decode_gqa, paged_prefill_gqa  # noqa: E402
else:
    paged_decode_batched = paged_decode_gqa = _paged_decode_torch
    paged_prefill_gqa = _paged_prefill_torch


def _block_tables_tensor(tables):
    R = len(tables)
    max_blk = max(len(t.block_ids) for t in tables)
    bt = torch.zeros(R, max_blk, dtype=torch.int32, device=DEVICE)
    for r, t in enumerate(tables):
        bt[r, :len(t.block_ids)] = torch.tensor(t.block_ids, dtype=torch.int32, device=DEVICE)
    return bt


@torch.no_grad()
def decode_logits(kv: PagedKVCache, last_tokens, tables, attn=None):
    # last_tokens: [R, 1]. tables: R BlockTables, EACH ALREADY extended with the
    # new token's slot (t.length includes the token we're generating; its block is
    # allocated, so t.physical(t.length-1) is valid).
    seq_lens = torch.tensor([t.length for t in tables], dtype=torch.int32, device=DEVICE)
    return _decode_forward(kv, last_tokens, seq_lens, _block_tables_tensor(tables), attn)


@torch.no_grad()
def _decode_forward(kv: PagedKVCache, last_tokens, seq_lens, bt, attn=None):
    # Device tensors in, logits out, no host syncs: this is the body the CUDA graphs capture.
    # attn: the paged attention kernel; None is K3, looked up at call time so a profiler can
    # rebind the module global.
    attn = attn or paged_decode_batched
    R = last_tokens.shape[0]
    positions = (seq_lens.long() - 1)[:, None]                                  # [R,1]
    # where each row's new K/V goes: one index pair per row, reused by every layer
    blk, off = last_token_slots(bt, seq_lens)

    h = embed(last_tokens)                 # [R, 1, hidden]
    cos, sin = rotary(h, positions)        # each [R, 1, head_dim]

    for i, layer in enumerate(layers):
        residual = h
        x = layer.input_layernorm(h)
        shp = (R, 1, -1, HEAD_DIM)
        q = layer.self_attn.q_proj(x).view(shp).transpose(1, 2)
        k = layer.self_attn.k_proj(x).view(shp).transpose(1, 2)
        v = layer.self_attn.v_proj(x).view(shp).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        kv.k_pool[i][blk, :, off, :] = k[:, :, 0, :]   # [R, H_kv, D] into R slots
        kv.v_pool[i][blk, :, off, :] = v[:, :, 0, :]

        o = attn(q[:, :, 0, :].contiguous(), kv.k_pool[i], kv.v_pool[i], bt, seq_lens, N_KV, SCALE)
        o = layer.self_attn.o_proj(o.reshape(R, 1, -1).to(h.dtype))
        h = residual + o
        h = h + layer.mlp(layer.post_attention_layernorm(h))

    h = final_norm(h)
    return lm_head(h[:, -1, :])            # [R, vocab]


MAX_RIDERS = 16   # prompts (chunks) per mixed step


@torch.no_grad()
def _mixed_forward(kv: PagedKVCache, last_tokens, seq_lens, bt, c_ids, c_pos, c_blk, c_off, c_last,
                   s_bt, s_start, s_len, s_off, attn=None):
    """_decode_forward over R decode rows plus C prompt tokens, chunks of prompts back to back, in
    one pass: every projection, norm and MLP runs on R + C tokens and every token's K/V is written
    to the pool. The rows attend through `attn` over their paged K/V. Each chunk (a segment) is the
    tokens at positions s_start .. s_start + s_len - 1 of its prompt, at s_off in the chunk; they
    attend through K6 (paged_prefill_gqa) to the prompt's K/V in the pool up to their own position:
    the earlier chunks', and this chunk's, which is written first. c_pos is each token's position
    in its prompt; c_blk, c_off its pool slot; c_last [L] indexes each segment's last token. Device
    tensors in, no host syncs: the body the mixed graphs capture. Returns logits [R + L, vocab]: the
    rows', then each segment's last token's."""
    attn = attn or paged_decode_batched
    R, C = last_tokens.shape[0], c_ids.shape[0]
    blk, off = last_token_slots(bt, seq_lens)
    blk, off = torch.cat((blk, c_blk)), torch.cat((off, c_off))
    h = embed(torch.cat((last_tokens[:, 0], c_ids))[:, None])               # [R + C, 1, hidden]
    cos, sin = rotary(h, torch.cat((seq_lens.long() - 1, c_pos))[:, None])
    shp = (R + C, 1, -1, HEAD_DIM)
    for i, layer in enumerate(layers):
        residual = h
        x = layer.input_layernorm(h)
        q = layer.self_attn.q_proj(x).view(shp).transpose(1, 2)
        k = layer.self_attn.k_proj(x).view(shp).transpose(1, 2)
        v = layer.self_attn.v_proj(x).view(shp).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        kv.k_pool[i][blk, :, off, :] = k[:, :, 0, :]
        kv.v_pool[i][blk, :, off, :] = v[:, :, 0, :]
        o = (attn(q[:R, :, 0, :].contiguous(), kv.k_pool[i], kv.v_pool[i], bt, seq_lens, N_KV, SCALE) if R
             else q.new_empty(0, N_Q, HEAD_DIM))
        oc = paged_prefill_gqa(q[R:, :, 0, :].contiguous(), kv.k_pool[i], kv.v_pool[i], s_bt, s_start, s_len, s_off,
                               N_KV, SCALE)
        o = layer.self_attn.o_proj(torch.cat((o, oc)).reshape(R + C, 1, -1).to(h.dtype))
        h = residual + o
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    return lm_head(final_norm(torch.cat((h[:R], h[R + c_last]))[:, -1, :]))


CHUNK_DTYPES = (torch.long,) * 5 + (torch.int32,) * 4   # chunk_inputs' fields, as _mixed_forward takes them


def chunk_inputs(chunks, pad_to=None, segments=None, scratch=0, width=None):
    """Host lists for _mixed_forward's prompt tokens: (ids, pos, blk, off, last) per token and per
    segment, then (s_bt, s_start, s_len, s_off) per segment. chunks: (request, start, n), tokens
    start .. start + n - 1 of the request's prompt, written into its table (reserved for the whole
    prompt). pad_to pads the tokens with ones outside every segment that write only (scratch, 0);
    segments pads the segments with empty ones; width pads each segment's block table."""
    ids, pos, blk, off, last, s_bt, s_start, s_len, s_off = [], [], [], [], [], [], [], [], []
    for r, start, n in chunks:
        b = r.table.block_ids
        s_off.append(len(ids))
        s_start.append(start)
        s_len.append(n)
        s_bt.append(b)
        ids += r.prompt_ids[start:start + n]
        pos += range(start, start + n)
        blk += [b[x // BLOCK_SIZE] for x in range(start, start + n)]
        off += [x % BLOCK_SIZE for x in range(start, start + n)]
        last.append(len(ids) - 1)
    n_pad = (pad_to or len(ids)) - len(ids)
    S = segments or len(chunks)
    W = width or max(map(len, s_bt))
    e = S - len(chunks)
    return (ids + [0] * n_pad, pos + [0] * n_pad, blk + [scratch] * n_pad, off + [0] * n_pad, last + [0] * e,
            [b + [scratch] * (W - len(b)) for b in s_bt] + [[scratch] * W] * e,
            s_start + [0] * e, s_len + [0] * e, s_off + [0] * e)


class DecodeGraphs:
    """CUDA graphs of _decode_forward, one per batch-size bucket.

    A decode step is host-bound: ~1,200 kernel launches, each issued by Python through the HF
    modules. Replaying a captured graph launches them all from one call. Inputs live in static
    buffers that each step overwrites; a batch is padded up to the next bucket with rows that
    read and write only a reserved scratch block, so padding never touches real K/V.
    With chunk_buckets, also one graph of _mixed_forward per (batch bucket, chunk bucket): a
    step's prompt tokens are padded up to the next bucket with tokens outside every segment that
    write only the scratch block, and its segments up to MAX_RIDERS with empty ones.
    """

    def __init__(self, kv: PagedKVCache, max_batch: int, max_seq_len: int, attn=None, chunk_buckets=()):
        self.kv = kv
        self.max_blocks = -(-max_seq_len // BLOCK_SIZE)
        self.scratch = kv.allocator.allocate()
        self.buckets = sorted({b for b in (1, 2, 4) if b < max_batch} | set(range(8, max_batch, 8)) | {max_batch})
        self.graphs = {}
        pool = torch.cuda.graph_pool_handle()
        for R in reversed(self.buckets):   # largest first, so smaller graphs reuse its memory
            tokens = torch.zeros(R, 1, dtype=torch.long, device=DEVICE)
            seq_lens = torch.ones(R, dtype=torch.int32, device=DEVICE)
            bt = torch.full((R, self.max_blocks), self.scratch, dtype=torch.int32, device=DEVICE)
            # Warm up on a side stream (Triton compile, cuBLAS workspace) before capturing.
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    _decode_forward(kv, tokens, seq_lens, bt, attn)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                out = _decode_forward(kv, tokens, seq_lens, bt, attn)
            self.graphs[R] = (graph, tokens, seq_lens, bt, out)
        self.chunk_buckets = tuple(sorted(chunk_buckets))
        for R in reversed(self.buckets):
            for C in reversed(self.chunk_buckets):
                empty = chunk_inputs([], C, MAX_RIDERS, self.scratch, self.max_blocks)
                bufs = (*self.graphs[R][1:4], *(torch.tensor(x, dtype=dt, device=DEVICE)
                                                for x, dt in zip(empty, CHUNK_DTYPES)))
                # the decode inputs are shared with the R bucket's decode graph: a step replays one
                # graph or the other, after filling them
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):
                        _mixed_forward(kv, *bufs, attn)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    out = _mixed_forward(kv, *bufs, attn)
                self.graphs[R, C] = (graph, bufs, out)
        # pinned host copies of each bucket's inputs, which __call__ fills; copied from the static
        # inputs so they start valid (padding rows on the scratch block), never uninitialized memory
        self.host = {R: tuple(t.cpu().pin_memory() for t in self.graphs[R][1:4])
                     for R in self.buckets}
        self.host.update({(R, C): tuple(t.cpu().pin_memory() for t in self.graphs[R, C][1][3:])
                          for R in self.buckets for C in self.chunk_buckets})
        # recorded after each call's host-to-device copies; fill() waits on it before overwriting the
        # pinned buffers those copies read (a step that samples nothing never syncs otherwise)
        self.inputs_copied = torch.cuda.Event()

    def fits(self, tables, chunks=()) -> bool:
        return (len(tables) <= self.buckets[-1]
                and all(len(t.block_ids) <= self.max_blocks for t in [*tables, *(r.table for r, _, _ in chunks)])
                and (not chunks or (bool(self.chunk_buckets) and sum(n for _, _, n in chunks) <= self.chunk_buckets[-1])))

    def fill(self, last_ids, tables, chunks=()):
        """Fill the pinned host inputs of the graph this step replays and return its key: the batch
        bucket, or (batch bucket, chunk bucket) with prompt chunks riding along."""
        self.inputs_copied.synchronize()
        R = len(tables)
        Rb = next(b for b in self.buckets if b >= R)
        th, sh, bh = self.host[Rb]
        tn, sn, bn = th.numpy(), sh.numpy(), bh.numpy()
        tn[:R, 0] = last_ids
        tn[R:] = 0
        sn[:R] = [t.length for t in tables]
        sn[R:] = 1
        bn.fill(self.scratch)
        for i, t in enumerate(tables):
            bn[i, :len(t.block_ids)] = t.block_ids
        if not chunks:
            return Rb
        Cb = next(b for b in self.chunk_buckets if b >= sum(n for _, _, n in chunks))
        for h, x in zip(self.host[Rb, Cb], chunk_inputs(chunks, Cb, MAX_RIDERS, self.scratch, self.max_blocks)):
            h.numpy()[:] = x
        return Rb, Cb

    @torch.no_grad()
    def __call__(self, last_ids, tables, chunks=()):
        """Replay the bucket's graph for these rows. last_ids: each row's last token as an int. The
        inputs are filled in pinned host buffers through their NumPy views, one slice per row (a
        Python list of max_blocks ints per row cost 1.7 ms a step at B=128,
        bench_decode_host_20261228T181250Z.json), then copied over without blocking; the next fill
        waits for those copies.
        With chunks (see chunk_inputs) the step replays the mixed graph and returns
        [R + len(chunks), vocab]: the rows' logits, then each chunk's last token's."""
        R = len(tables)
        key = self.fill(last_ids, tables, chunks)
        Rb = key[0] if chunks else key
        _, tokens, seq_lens, bt, out = self.graphs[Rb]
        for buf, h in zip((tokens, seq_lens, bt), self.host[Rb]):
            buf.copy_(h, non_blocking=True)
        if not chunks:
            self.inputs_copied.record()
            self.graphs[Rb][0].replay()
            # A view of the static output: the next replay overwrites it, so consume it first.
            return out[:R]
        graph, bufs, out = self.graphs[key]
        for buf, h in zip(bufs[3:], self.host[key]):
            buf.copy_(h, non_blocking=True)
        self.inputs_copied.record()
        graph.replay()
        return torch.cat((out[:R], out[Rb:Rb + len(chunks)]))


# ---- glue: scatter a prompt's K/V (all layers) into the pool, building its table ----

def _blocks(tokens):
    return -(-tokens // BLOCK_SIZE)


def scatter_prompt(kv: PagedKVCache, prompt_cache):
    table = kv.new_table()
    if not kv.write_prompt(table, prompt_cache):
        raise RuntimeError("KV pool too small for this prompt")
    return table


def _new_pool(num_blocks=512):
    return PagedKVCache(num_blocks, N_LAYERS, N_KV, HEAD_DIM,
                        dtype=(torch.bfloat16 if DEVICE == "cuda" else torch.float32), device=DEVICE)


# ---- T2a: a single custom decode step must match the model's decode ----

def test_decode_step():
    prompt = "Explain what a KV cache is in two sentences."
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=False)
    input_ids = tok(text, return_tensors="pt")["input_ids"].to(DEVICE)

    out = model(input_ids=input_ids, use_cache=True)
    prompt_cache = out.past_key_values
    first = out.logits[:, -1, :].argmax(-1, keepdim=True)     # [1,1]

    # Scatter the prompt into our pool FIRST: model(..., past_key_values=prompt_cache)
    # below MUTATES prompt_cache in place (appends `first`), so reading it after that
    # would double-scatter the first token. Order matters.
    kv = _new_pool()
    table = scatter_prompt(kv, prompt_cache)                  # P prompt tokens

    # reference: the model's own next-step logits (this appends `first` to prompt_cache)
    ref = model(input_ids=first, past_key_values=prompt_cache, use_cache=True).logits[:, -1, :]

    # ours: extend the table by the new token, run our custom forward
    table.append_token()                                     # reserve the first-token slot
    got = decode_logits(kv, first, [table])                  # [1, vocab]

    same_tok = (got.argmax(-1) == ref.argmax(-1)).all().item()
    max_err = (got.float() - ref.float()).abs().max().item()
    print(f"T2a: next-token match={same_tok} | max logit abs err {max_err:.3e}")
    assert same_tok, "argmax diverged — a layer/RoPE/scatter/kernel-wiring bug"
    print("T2a OK — custom kernel decode step matches the model.")


def _generator(seed):
    # CPU generator: a draw is one scalar per row per step, so it never needs the GPU, and a
    # request's stream of draws doesn't depend on what else is in the batch.
    g = torch.Generator()
    if seed is None:
        g.seed()
    else:
        g.manual_seed(seed)
    return g


@torch.no_grad()
def sample(logits, reqs):
    """Next token and its logprob for each row of logits [R, vocab], under each request's
    temperature / top_p / generator. Returns ([R] long ids, [R] fp32 logprobs) on logits' device.

    The logprob is log_softmax(logits / T) at the chosen token in fp32, T=1 for greedy rows:
    the quantity a policy-gradient trainer recomputes. With top_p < 1 it is the full tempered
    distribution's logprob, not the nucleus's (the sampling probability is higher by 1/nucleus
    mass), so a GRPO rollout samples with top_p = 1.
    Sampled rows draw one float64 uniform each from their own generator and invert the CDF, in
    vocab order, of their distribution (top-p rows: restricted to the nucleus; tokens tied with
    its smallest probability are kept). Greedy rows (temperature 0) take argmax of the raw
    logits, exactly as before sampling existed.
    """
    dev, R = logits.device, logits.shape[0]
    sampled = [i for i, r in enumerate(reqs) if r.temperature > 0]
    if len(sampled) < R:
        # Every row's argmax and its T=1 logprob in one pass, without a [R, vocab] fp32 copy:
        # that is all a greedy row needs. Sampled rows overwrite theirs below.
        ids, lps = (argmax_logprob if logits.is_cuda else _argmax_logprob_torch)(logits)
    else:
        ids = torch.empty(R, dtype=torch.long, device=dev)
        lps = torch.empty(R, dtype=torch.float32, device=dev)
    if sampled:
        rows = torch.tensor(sampled, device=dev)
        temps = torch.tensor([reqs[i].temperature for i in sampled], device=dev)
        # sampled rows need their whole tempered distribution for the CDF anyway; an all-sampled
        # batch (a GRPO rollout) skips the gather copy
        sub = logits if len(sampled) == R else logits[rows]
        logp = torch.log_softmax(sub.float() / temps[:, None], dim=-1)
        top_p = torch.tensor([reqs[i].top_p for i in sampled], device=dev)
        u = torch.cat([torch.rand(1, generator=reqs[i].generator, dtype=torch.float64) for i in sampled]).to(dev)
        # float64: an fp32 CDF over 151,936 tokens can't resolve tokens below ~1e-7 of mass
        probs = logp.double().exp()
        nucleus = top_p < 1
        if nucleus.any():
            # Only top-p rows: the nucleus is the smallest set of most likely tokens whose mass
            # reaches top_p (the top token always survives). The sort only finds its smallest
            # probability.
            sub = probs[nucleus]
            sp = sub.sort(-1, descending=True).values
            kept = ((sp.cumsum(-1) - sp) < top_p[nucleus, None]).sum(-1, keepdim=True)
            probs[nucleus] = sub * (sub >= sp.gather(1, kept - 1))
        # Invert the CDF in vocab order, not sorted order: then logit noise (bf16, batch shape)
        # moves each token's interval by the noise, while in sorted order two near-tied tokens
        # trading places would hand a draw to a different token.
        cdf = probs.cumsum(-1)
        total = cdf[:, -1]
        # strictly below total, so a right-sided search always lands on a token with mass (u * total
        # rounding up to total would run past the end, onto the padded last vocab id)
        x = torch.minimum(u * total, torch.nextafter(total, torch.zeros_like(total)))
        drawn = torch.searchsorted(cdf, x[:, None], right=True)
        ids[rows] = drawn.squeeze(1)
        lps[rows] = logp.gather(1, drawn).squeeze(1)
    return ids, lps


# full continuous batching generation through the kernel
@dataclass
class Req:
    id: int
    prompt: object                # str (one user turn) | list of chat messages | list of token ids
    max_new_tokens: int = 64
    table: object = None
    prompt_ids: list = None       # tokenized once, kept if admission is deferred
    siblings: list = field(default_factory=list)   # other samples of this prompt (submit_group)
    temperature: float = 0.0      # 0 = greedy
    top_p: float = 1.0
    generator: torch.Generator = None
    logprobs: list = field(default_factory=list)    # fp32 logprob of each output token, see sample()
    last_id: int = None           # the last token, the next decode step's input
    prefilled: int = 0            # prompt tokens whose K/V is in the pool (mixed steps)
    output_ids: list = field(default_factory=list)
    finished: bool = False


# The configuration every result before batched prefill was measured with: eager decode,
# one prefill forward per request, admit as soon as a slot frees.
SERIAL_EAGER = dict(cuda_graphs=False, prefill_batch_tokens=None, min_admit=1, packed_prefill=False,
                    gqa_attention=False, mixed_budget=None)


def default_min_admit(max_batch_size):
    """Free slots to wait for before admitting while rows run: 1/16 of the batch, at least 4.
    Each prefill forward costs at least ~47 ms however few tokens it runs, so larger admissions save
    forwards, while slots idle as they wait. The rule is fitted to the two batch sizes measured
    (bench_admit_20261227T043716Z.json), where it picks the best measured setting: 8 at B=128 (+6.6%
    tok/s over 4; 16 gave +5.6%) and 4 at B=32 (8 gave -0.25%). The floor decides below B=80, 1/16
    above; it does not hold the idle share constant (4/32 is 12.5%, 8/128 is 6.25%). Other batch
    sizes are untested: interpolated between 32 and 128, extrapolated outside."""
    return max(4, max_batch_size // 16)


class PagedKernelEngine:
    def __init__(self, max_batch_size=8, num_blocks=2048, cuda_graphs=DEVICE == "cuda",
                 max_seq_len=2048, prefill_batch_tokens=2048, min_admit=None, packed_prefill=True,
                 gqa_attention=True, mixed_budget=256):
        """Defaults are the fastest measured configuration; SERIAL_EAGER gives the old one.
        prefill_batch_tokens: token budget for one batched prefill forward (padding included
        unless packed); None prefills each request alone. min_admit: while rows are running, wait until this many
        slots are free (or the queue is shorter) before admitting, so admissions share a
        prefill forward instead of paying one each. 1 admits as soon as any slot frees; None
        takes default_min_admit(max_batch_size).
        packed_prefill: a batched prefill forward runs its prompts as one unpadded sequence
        with a block-diagonal causal mask; prefill_batch_tokens then counts real tokens.
        gqa_attention: decode attention through K5 (one program per sequence and KV head)
        instead of K3 (one per query head).
        mixed_budget: prompts are not prefilled on their own. A prompt takes its slot and its
        blocks at admission, then rides on decode steps: each step runs the decode rows plus up to
        mixed_budget prompt tokens, FIFO over the waiting prompts (at most MAX_RIDERS of them),
        splitting the last one where the budget ends. A prompt takes its first token from the step
        that runs its last chunk. None prefills each admission in its own forwards instead (the
        default before Dec 31; prefill_batch_tokens and packed_prefill apply only then). 256 is the
        knee of the measured budget sweep (bench_split_20261229T233634Z.json: 128 gave -3.5% tok/s
        at B=128, 512 +3.9% at a higher P99 TPOT, 256 +11.0%)."""
        self.max_batch_size = max_batch_size
        self.prefill_batch_tokens = prefill_batch_tokens
        self.min_admit = default_min_admit(max_batch_size) if min_admit is None else min_admit
        self.packed_prefill = packed_prefill
        # one (tokens run, padding included; real prompt tokens; seconds) per prefill forward
        self.prefill_log = []
        self.attn = paged_decode_gqa if gqa_attention else None
        self.kv = _new_pool(num_blocks)
        # The graphs reserve one scratch block from the pool for padding rows.
        self.mixed_budget = mixed_budget
        chunks = () if mixed_budget is None else (*(b for b in (32, 64, 128, 256, 512, 1024) if b < mixed_budget), mixed_budget)
        self.graphs = DecodeGraphs(self.kv, max_batch_size, max_seq_len, self.attn, chunks) if cuda_graphs else None
        # admitted prompts whose prefill rides on decode steps, each with the blocks it may still need
        # beyond its prompt's (reserved at admission)
        self.pending = []
        # one (decode rows, prompt tokens, chunks, final chunks) per mixed step
        self.mixed_log = []
        self.waiting, self.running, self.completed = [], [], []
        self._ids = itertools.count()

    def _req(self, prompt, max_new_tokens, temperature, top_p, seed):
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens={max_new_tokens}: admission reserves at least one token")
        if temperature < 0 or not 0 < top_p <= 1:
            raise ValueError(f"temperature={temperature}, top_p={top_p}")
        return Req(next(self._ids), prompt, max_new_tokens, temperature=temperature, top_p=top_p,
                   generator=_generator(seed))

    def submit(self, prompt, max_new_tokens=64, temperature=0.0, top_p=1.0, seed=None):
        """prompt: a string (sent as one user turn), a list of chat messages, or token ids.
        seed fixes the request's samples; None draws a fresh seed."""
        r = self._req(prompt, max_new_tokens, temperature, top_p, seed)
        self.waiting.append(r)
        return r

    def submit_group(self, prompt, n, max_new_tokens=64, temperature=0.0, top_p=1.0, seed=None):
        """n sequences continuing one prompt (n samples per prompt, as in GRPO). The prompt is
        prefilled once; the n sequences share its KV blocks and are admitted together. Each
        sample has its own generator (seeded from (seed, j)), so each draws its own first token
        from the shared prompt logits."""
        if not 1 <= n <= self.max_batch_size:
            raise ValueError(f"group of {n} can't fit max_batch_size={self.max_batch_size}")
        reqs = [self._req(prompt, max_new_tokens, temperature, top_p,
                          None if seed is None else hash((seed, j)) & (2 ** 63 - 1)) for j in range(n)]
        reqs[0].siblings = reqs[1:]
        self.waiting.append(reqs[0])
        return reqs

    def _prompt_ids(self, r):
        if r.prompt_ids is None:
            p = r.prompt
            if isinstance(p, str):
                p = [{"role": "user", "content": p}]
            if p and all(isinstance(t, int) for t in p):
                r.prompt_ids = list(p)
            else:
                text = tok.apply_chat_template(p, add_generation_prompt=True, tokenize=False)
                r.prompt_ids = tok(text)["input_ids"]
        return r.prompt_ids

    @torch.no_grad()
    def _admit(self):
        free_slots = self.max_batch_size - len(self.running) - sum(1 + len(r.siblings) for r, _ in self.pending)
        if not self.waiting or free_slots == 0:
            return
        # a queue shorter than min_admit is admitted as soon as it fits, so low load waits for nothing
        if (self.running or self.pending) and free_slots < min(self.min_admit, len(self.waiting)):
            return
        # Take requests FIFO while slots and KV blocks last. Admission reserves every block a
        # sequence can ever need (prompt + max_new_tokens), and keeps back what running rows
        # may still grow into, so a decode step never runs out of blocks: there is no
        # preemption to recover with. A request that doesn't fit waits for rows to retire.
        budget = self.kv.allocator.num_free() - sum(
            _blocks(r.table.length + r.max_new_tokens - len(r.output_ids)) - len(r.table.block_ids)
            for r in self.running) - sum(need for _, need in self.pending)
        batch, slots = [], 0
        while self.waiting:
            r = self.waiting[0]
            p, n_seqs = len(self._prompt_ids(r)), 1 + len(r.siblings)
            if slots + n_seqs > free_slots:
                break
            # The prompt's full blocks are shared by the group; each sequence owns the rest of
            # its blocks up to its final length (the last generated token is never written).
            shared = p // BLOCK_SIZE
            need = shared + n_seqs * (_blocks(p + r.max_new_tokens - 1) - shared)
            if need > budget:
                if not self.running and not self.pending and not batch:
                    self.waiting.pop(0)   # drop it, so the next run() isn't stuck behind it
                    raise RuntimeError(f"{n_seqs} x ({p} prompt + {r.max_new_tokens} new) tokens "
                                       "can never fit the KV pool")
                break
            budget -= need
            slots += n_seqs
            r = self.waiting.pop(0)
            if self.mixed_budget is None:
                batch.append(r)
                continue
            r.table = self.kv.new_table()
            if not r.table.reserve(p):
                raise RuntimeError("KV pool short after the admission check")
            self.pending.append((r, need - len(r.table.block_ids)))
        # Sorting by length keeps left padding small within each prefill forward.
        batch.sort(key=lambda r: len(r.prompt_ids))
        group, real = [], 0
        for r in batch:
            real += len(r.prompt_ids)
            tokens = real if self.packed_prefill else (len(group) + 1) * len(r.prompt_ids)
            if group and (self.prefill_batch_tokens is None or tokens > self.prefill_batch_tokens):
                self._prefill(group)
                group, real = [], len(r.prompt_ids)
            group.append(r)
        if group:
            self._prefill(group)

    def _prefill(self, group):
        """One HF forward for the whole group, left-padded or packed, then one batched K/V write."""
        t0 = time.perf_counter()
        lens = [len(r.prompt_ids) for r in group]
        packed = self.packed_prefill and len(group) > 1
        # Only each prompt's last position gets logits; a full [B, L, vocab] tensor for a batch
        # of long prompts would be gigabytes.
        if packed:
            ids, mask, positions, last = packed_batch([r.prompt_ids for r in group])
            kwargs = {"attention_mask": mask, "position_ids": positions, "logits_to_keep": last}
        else:
            ids, mask, positions = left_padded_batch([r.prompt_ids for r in group])
            kwargs = {"logits_to_keep": 1}
            if len(group) > 1:
                kwargs.update(attention_mask=mask, position_ids=positions)
        out = model(input_ids=ids, use_cache=True, **kwargs)
        # [prompts, vocab]: packed logits come back [1, prompts, vocab], padded [prompts, 1, vocab]
        last_logits = out.logits[0] if packed else out.logits[:, -1]
        tables = [self.kv.new_table() for _ in group]
        if not self.kv.write_prompts(tables, out.past_key_values, lens, packed=packed):
            raise RuntimeError("KV pool short after the admission check")
        # every sequence draws its first token from its prompt's logits row; a group's samples
        # share the row but not the draw
        seqs = [s for r in group for s in (r, *r.siblings)]
        rows = torch.tensor([i for i, r in enumerate(group) for _ in range(1 + len(r.siblings))],
                            device=out.logits.device)
        first, first_lp = sample(last_logits[rows], seqs)
        first_ids, first_lps = first.tolist(), first_lp.tolist()
        # .tolist() synced, and every step before this one ended in a sync: GPU time included
        self.prefill_log.append((ids.numel(), sum(lens), time.perf_counter() - t0))
        self._start(group, tables, first_ids, first_lps)

    def _start(self, group, tables, first_ids, first_lps):
        """Route each prefilled prompt's sequences after their first token: fork the group's
        siblings onto the prompt's blocks, then finish or start decoding each sequence. first_ids,
        first_lps: one per sequence, a group's siblings after its first."""
        j = 0
        for i, r in enumerate(group):
            r.table = tables[i]
            children = self.kv.fork(r.table, len(r.siblings)) if r.siblings else []
            if children is None:
                raise RuntimeError("KV pool short for a group after the admission check")
            for seq, table in zip([r, *r.siblings], [r.table, *children]):
                tid = int(first_ids[j])
                seq.table, seq.last_id, seq.prompt_ids = table, tid, r.prompt_ids
                seq.output_ids.append(tid)
                seq.logprobs.append(first_lps[j])
                j += 1
                if tid in EOS_IDS or seq.max_new_tokens <= 1:
                    seq.finished = True
                    seq.table.free_all()
                    self.completed.append(seq)
                else:
                    self.running.append(seq)

    def _chunks(self):
        """This step's prompt chunks, (request, start, n): FIFO over pending, up to mixed_budget
        tokens and MAX_RIDERS chunks, the last one cut where the budget ends."""
        chunks, left = [], self.mixed_budget
        for r, _ in self.pending:
            if not left or len(chunks) == MAX_RIDERS:
                break
            n = min(left, len(r.prompt_ids) - r.prefilled)
            chunks.append((r, r.prefilled, n))
            left -= n
        return chunks

    @torch.no_grad()
    def _decode_step(self):
        chunks = self._chunks() if self.pending else []
        if not self.running and not chunks:
            return
        for r in self.running:
            if not r.table.append_token():
                raise RuntimeError("KV pool short for a row whose blocks admission reserved")
        live = list(self.running)
        tables = [r.table for r in live]
        last_ids = [r.last_id for r in live]
        R = len(live)
        if self.graphs is not None and self.graphs.fits(tables, chunks):
            logits = self.graphs(last_ids, tables, chunks)
        elif chunks:
            last = torch.tensor(last_ids, dtype=torch.long, device=DEVICE).reshape(R, 1)
            seq_lens = torch.tensor([t.length for t in tables], dtype=torch.int32, device=DEVICE)
            bt = _block_tables_tensor(tables) if tables else torch.zeros(0, 1, dtype=torch.int32, device=DEVICE)
            c = [torch.tensor(x, dtype=dt, device=DEVICE) for x, dt in zip(chunk_inputs(chunks), CHUNK_DTYPES)]
            logits = _mixed_forward(self.kv, last, seq_lens, bt, *c, self.attn)
        else:
            last = torch.tensor(last_ids, dtype=torch.long, device=DEVICE)[:, None]
            logits = decode_logits(self.kv, last, tables, self.attn)
        # a prompt's first token comes from its final chunk's row, one draw per sequence of its group
        final = [j for j, (r, start, n) in enumerate(chunks) if start + n == len(r.prompt_ids)]
        starting = [chunks[j][0] for j in final]
        seqs = live + [s for r in starting for s in (r, *r.siblings)]
        if chunks:
            logits = logits[torch.tensor(list(range(R)) + [R + j for j in final for _ in range(1 + len(chunks[j][0].siblings))],
                                         dtype=torch.long, device=logits.device)]
        # logits may be the graph's static output: sample() consumes it before the next replay
        nxt, lp = sample(logits, seqs)
        # one sync for both: float64 holds every token id and every fp32 logprob exactly
        ids, lps = torch.stack((nxt.double(), lp.double())).tolist()
        if chunks:
            for r, _, n in chunks:
                r.prefilled += n
            self.pending = [(r, need) for r, need in self.pending if r.prefilled < len(r.prompt_ids)]
            self.mixed_log.append((R, sum(n for _, _, n in chunks), len(chunks), len(final)))
            self._start(starting, [r.table for r in starting], ids[R:], lps[R:])
        for r, tid, lpi in zip(live, ids[:R], lps[:R]):
            tid = int(tid)
            r.output_ids.append(tid)
            r.logprobs.append(lpi)
            r.last_id = tid
            if tid in EOS_IDS or len(r.output_ids) >= r.max_new_tokens:
                r.finished = True

    @torch.no_grad()
    def _retire(self):
        keep = []
        for r in self.running:
            if r.finished:
                r.table.free_all()
                self.completed.append(r)
            else:
                keep.append(r)
        self.running = keep

    def step(self):
        self._admit(); self._decode_step(); self._retire()

    def run(self):
        """Runs until idle and returns the requests completed since the last run()."""
        while self.waiting or self.running or self.pending:
            self.step()
        done, self.completed = self.completed, []
        return done


def test_generate_matches():
    from engine import generate
    TARGET = "Explain what a KV cache is in two sentences."
    CAP = 24
    ref = generate(TARGET, max_new_tokens=CAP)["output_ids"]

    eng = PagedKernelEngine(max_batch_size=4, num_blocks=512)
    rt = eng.submit(TARGET, max_new_tokens=CAP)
    eng.submit("Hi.", max_new_tokens=CAP)
    eng.submit("Write a long, detailed essay about how CPUs work.", max_new_tokens=CAP)
    got = {r.id: r.output_ids for r in eng.run()}[rt.id]

    n = 0
    for a, b in zip(ref, got):
        if a == b:
            n += 1
        else:
            break
    print(f"T2b: matched {n}/{len(ref)} leading tokens vs generate() (bf16; tail drift = "
          f"kernel-vs-SDPA reduction order, not a bug)")
    print("  generate:", tok.decode(ref, skip_special_tokens=True))
    print("  kernel  :", tok.decode(got, skip_special_tokens=True))


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("Needs a CUDA GPU — run on Modal: modal run bench/modal_tier2.py")
    else:
        test_decode_step()        # T2a
        test_generate_matches()   # T2b
