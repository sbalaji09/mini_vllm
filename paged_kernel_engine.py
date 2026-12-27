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


def _argmax_logprob_torch(logits):
    """Same contract as paged_attention.argmax_logprob, in plain torch, for CPU runs."""
    ids = logits.argmax(-1)
    return ids, torch.log_softmax(logits.float(), dim=-1).gather(1, ids[:, None]).squeeze(1)


if DEVICE == "cuda":
    from paged_attention import argmax_logprob, paged_decode_batched, paged_decode_gqa  # noqa: E402
else:
    paged_decode_batched = paged_decode_gqa = _paged_decode_torch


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


class DecodeGraphs:
    """CUDA graphs of _decode_forward, one per batch-size bucket.

    A decode step is host-bound: ~1,200 kernel launches, each issued by Python through the HF
    modules. Replaying a captured graph launches them all from one call. Inputs live in static
    buffers that each step overwrites; a batch is padded up to the next bucket with rows that
    read and write only a reserved scratch block, so padding never touches real K/V.
    """

    def __init__(self, kv: PagedKVCache, max_batch: int, max_seq_len: int, attn=None):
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

    def fits(self, tables) -> bool:
        return len(tables) <= self.buckets[-1] and all(len(t.block_ids) <= self.max_blocks for t in tables)

    @torch.no_grad()
    def __call__(self, last_tokens, tables):
        R = len(tables)
        Rb = next(b for b in self.buckets if b >= R)
        graph, tokens, seq_lens, bt, out = self.graphs[Rb]
        pad = Rb - R
        tokens[:R].copy_(last_tokens)
        tokens[R:].zero_()
        seq_lens.copy_(torch.tensor([t.length for t in tables] + [1] * pad, dtype=torch.int32))
        rows = [t.block_ids + [self.scratch] * (self.max_blocks - len(t.block_ids)) for t in tables]
        rows += [[self.scratch] * self.max_blocks] * pad
        bt.copy_(torch.tensor(rows, dtype=torch.int32))
        graph.replay()
        # A view of the static output: the next replay overwrites it, so consume it first.
        return out[:R]


@torch.no_grad()
def _prefill_forward(kv: PagedKVCache, ids, positions, seg, blk, off, last):
    """One packed prefill forward through the model's own modules. Device tensors in, logits at
    `last` out, no host syncs: the body PrefillGraphs captures. ids, positions, seg, blk, off are
    [T]: token ids; positions, restarting at 0 for each prompt; the prompt each token belongs to
    (a padding token gets a seg of its own, so it attends only to itself); the pool slot (block,
    offset) its K/V is written to. last [L]: the tokens to return logits for. Returns [L, vocab]."""
    T = ids.shape[0]
    idx = torch.arange(T, device=ids.device)
    # causal within a prompt, nothing across prompts; True = attend
    mask = ((seg[:, None] == seg[None, :]) & (idx[:, None] >= idx[None, :]))[None, None]
    h = embed(ids[None])                   # [1, T, hidden]
    cos, sin = rotary(h, positions[None])
    shp = (1, T, -1, HEAD_DIM)
    for i, layer in enumerate(layers):
        residual = h
        x = layer.input_layernorm(h)
        q = layer.self_attn.q_proj(x).view(shp).transpose(1, 2)    # [1, H_q, T, D]
        k = layer.self_attn.k_proj(x).view(shp).transpose(1, 2)    # [1, H_kv, T, D]
        v = layer.self_attn.v_proj(x).view(shp).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        kv.k_pool[i][blk, :, off, :] = k[0].transpose(0, 1)       # [T, H_kv, D] into T slots
        kv.v_pool[i][blk, :, off, :] = v[0].transpose(0, 1)
        # KV heads expanded for SDPA, as HF's SDPA path does with a mask
        k, v = (t.repeat_interleave(N_Q // N_KV, dim=1) for t in (k, v))
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=SCALE)
        o = layer.self_attn.o_proj(o.transpose(1, 2).reshape(1, T, -1))
        h = residual + o
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    return lm_head(final_norm(h[0, last]))  # [L, vocab]


def prefill_inputs(prompts, tables, pad_to=None, rows=None, scratch=0):
    """Host lists for _prefill_forward: prompts (token-id lists) back to back, each into its table,
    whose blocks are already reserved from position 0. pad_to: pad the token dimension with tokens
    that read only themselves and write only (scratch, 0); rows: pad last with 0 (logits discarded)."""
    ids, positions, seg, blk, off, last = [], [], [], [], [], []
    for j, (p, t) in enumerate(zip(prompts, tables)):
        ids += p
        positions += range(len(p))
        seg += [j] * len(p)
        blk += [t.block_ids[x // BLOCK_SIZE] for x in range(len(p))]
        off += [x % BLOCK_SIZE for x in range(len(p))]
        last.append(len(ids) - 1)
    n_pad = (pad_to or len(ids)) - len(ids)
    ids += [0] * n_pad
    positions += [0] * n_pad
    seg += range(-1, -1 - n_pad, -1)
    blk += [scratch] * n_pad
    off += [0] * n_pad
    last += [0] * ((rows or len(last)) - len(last))
    return ids, positions, seg, blk, off, last


class PrefillGraphs:
    """CUDA graphs of _prefill_forward, one per packed-token bucket.

    An eager prefill forward has a host floor of ~47 ms (about 1,300 kernel launches issued from
    Python through the HF modules), whatever its size; mid-run admissions are mostly a few hundred
    tokens, so most forwards sit on it. A group is padded up to the next bucket with tokens that
    attend only to themselves and write only a reserved scratch slot, so padding never touches a
    real slot; last is padded to max_rows with rows whose logits are discarded. Groups larger than
    the largest bucket run eager.
    """
    BUCKETS = (256, 512, 1024, 2048)

    def __init__(self, kv: PagedKVCache, max_rows: int, buckets=BUCKETS):
        self.kv, self.max_rows, self.buckets = kv, max_rows, tuple(sorted(buckets))
        self.scratch = kv.allocator.allocate()
        self.graphs = {}
        pool = torch.cuda.graph_pool_handle()
        for T in reversed(self.buckets):   # largest first, so smaller graphs reuse its memory
            bufs = [torch.tensor(x, dtype=torch.long, device=DEVICE)
                    for x in prefill_inputs([], [], pad_to=T, rows=max_rows, scratch=self.scratch)]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    _prefill_forward(kv, *bufs)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                out = _prefill_forward(kv, *bufs)
            self.graphs[T] = (graph, bufs, out)

    def bucket(self, n_tokens, n_rows):
        """The smallest bucket that holds n_tokens, or None to run eager."""
        if n_rows > self.max_rows:
            return None
        return next((b for b in self.buckets if b >= n_tokens), None)

    @torch.no_grad()
    def __call__(self, prompts, tables):
        T = self.bucket(sum(map(len, prompts)), len(prompts))
        graph, bufs, out = self.graphs[T]
        for buf, x in zip(bufs, prefill_inputs(prompts, tables, pad_to=T, rows=self.max_rows, scratch=self.scratch)):
            buf.copy_(torch.tensor(x, dtype=torch.long))
        graph.replay()
        # A view of the static output: the next replay overwrites it, so consume it first.
        return out[:len(prompts)], T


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
    last_token: torch.Tensor = None
    output_ids: list = field(default_factory=list)
    finished: bool = False


# The configuration every result before batched prefill was measured with: eager decode,
# one prefill forward per request, admit as soon as a slot frees.
SERIAL_EAGER = dict(cuda_graphs=False, prefill_batch_tokens=None, min_admit=1, packed_prefill=False,
                    gqa_attention=False)


class PagedKernelEngine:
    def __init__(self, max_batch_size=8, num_blocks=2048, cuda_graphs=DEVICE == "cuda",
                 max_seq_len=2048, prefill_batch_tokens=2048, min_admit=4, packed_prefill=True,
                 gqa_attention=True, prefill_graphs=False):
        """Defaults are the fastest measured configuration; SERIAL_EAGER gives the old one.
        prefill_batch_tokens: token budget for one batched prefill forward (padding included
        unless packed); None prefills each request alone. min_admit: while rows are running, wait until this many
        slots are free (or the queue is shorter) before admitting, so admissions share a
        prefill forward instead of paying one each. 1 admits as soon as any slot frees.
        packed_prefill: a batched prefill forward runs its prompts as one unpadded sequence
        with a block-diagonal causal mask; prefill_batch_tokens then counts real tokens.
        gqa_attention: decode attention through K5 (one program per sequence and KV head)
        instead of K3 (one per query head).
        prefill_graphs: prefill through _prefill_forward (the model's own modules, K/V written
        straight into the pool) instead of HF's forward plus write_prompts, replayed from
        PrefillGraphs when cuda_graphs is on. Needs packed_prefill."""
        if prefill_graphs and not packed_prefill:
            raise ValueError("prefill_graphs runs packed prefill; set packed_prefill=True")
        self.max_batch_size = max_batch_size
        self.prefill_batch_tokens = prefill_batch_tokens
        self.min_admit = min_admit
        self.packed_prefill = packed_prefill
        # one (tokens run, padding included; real prompt tokens; seconds) per prefill forward
        self.prefill_log = []
        self.attn = paged_decode_gqa if gqa_attention else None
        self.kv = _new_pool(num_blocks)
        # The graphs reserve one scratch block from the pool for padding rows.
        self.graphs = DecodeGraphs(self.kv, max_batch_size, max_seq_len, self.attn) if cuda_graphs else None
        self.prefill_graphs = prefill_graphs
        self.pgraphs = PrefillGraphs(self.kv, max_batch_size) if prefill_graphs and cuda_graphs else None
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
        free_slots = self.max_batch_size - len(self.running)
        if not self.waiting or free_slots == 0:
            return
        if self.running and free_slots < min(self.min_admit, len(self.waiting)):
            return
        # Take requests FIFO while slots and KV blocks last. Admission reserves every block a
        # sequence can ever need (prompt + max_new_tokens), and keeps back what running rows
        # may still grow into, so a decode step never runs out of blocks: there is no
        # preemption to recover with. A request that doesn't fit waits for rows to retire.
        budget = self.kv.allocator.num_free() - sum(
            _blocks(r.table.length + r.max_new_tokens - len(r.output_ids)) - len(r.table.block_ids)
            for r in self.running)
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
                if not self.running and not batch:
                    self.waiting.pop(0)   # drop it, so the next run() isn't stuck behind it
                    raise RuntimeError(f"{n_seqs} x ({p} prompt + {r.max_new_tokens} new) tokens "
                                       "can never fit the KV pool")
                break
            budget -= need
            slots += n_seqs
            batch.append(self.waiting.pop(0))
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
        if self.prefill_graphs:
            tables = [self.kv.new_table() for _ in group]
            if not all(t.reserve(p) for t, p in zip(tables, lens)):
                raise RuntimeError("KV pool short after the admission check")
            prompts = [r.prompt_ids for r in group]
            T = self.pgraphs.bucket(sum(lens), len(group)) if self.pgraphs is not None else None
            if T is not None:
                last_logits, run = self.pgraphs(prompts, tables)
            else:
                x = [torch.tensor(a, dtype=torch.long, device=DEVICE) for a in prefill_inputs(prompts, tables)]
                last_logits, run = _prefill_forward(self.kv, *x), sum(lens)
            self._first_tokens(group, tables, last_logits, run, lens, t0)
            return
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
        self._first_tokens(group, tables, last_logits, ids.numel(), lens, t0)

    def _first_tokens(self, group, tables, last_logits, tokens_run, lens, t0):
        """Draw every sequence's first token from its prompt's logits row (a group's samples share
        the row but not the draw), log the forward, fork siblings and route each sequence."""
        seqs = [s for r in group for s in (r, *r.siblings)]
        rows = torch.tensor([i for i, r in enumerate(group) for _ in range(1 + len(r.siblings))],
                            device=last_logits.device)
        first, first_lp = sample(last_logits[rows], seqs)
        first_ids, first_lps = first.tolist(), first_lp.tolist()
        # .tolist() synced, and every step before this one ended in a sync: GPU time included
        self.prefill_log.append((tokens_run, sum(lens), time.perf_counter() - t0))
        j = 0
        for i, r in enumerate(group):
            r.table = tables[i]
            children = self.kv.fork(r.table, len(r.siblings)) if r.siblings else []
            if children is None:
                raise RuntimeError("KV pool short for a group after the admission check")
            for seq, table in zip([r, *r.siblings], [r.table, *children]):
                tid = first_ids[j]
                seq.table, seq.last_token, seq.prompt_ids = table, first[j:j + 1, None], r.prompt_ids
                seq.output_ids.append(tid)
                seq.logprobs.append(first_lps[j])
                j += 1
                if tid in EOS_IDS or seq.max_new_tokens <= 1:
                    seq.finished = True
                    seq.table.free_all()
                    self.completed.append(seq)
                else:
                    self.running.append(seq)

    @torch.no_grad()
    def _decode_step(self):
        if not self.running:
            return
        
        for r in self.running:
            if not r.table.append_token():
                raise RuntimeError("KV pool short for a row whose blocks admission reserved")
        live = self.running

        last = torch.cat([r.last_token for r in live], dim=0)
        tables = [r.table for r in live]
        if self.graphs is not None and self.graphs.fits(tables):
            logits = self.graphs(last, tables)
        else:
            logits = decode_logits(self.kv, last, tables, self.attn)
        # logits may be the graph's static output: sample() consumes it before the next replay
        nxt, lp = sample(logits, live)
        for i, (r, tid, lpi) in enumerate(zip(live, nxt.tolist(), lp.tolist())):
            r.output_ids.append(tid)
            r.logprobs.append(lpi)
            r.last_token = nxt[i:i + 1, None]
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
        while self.waiting or self.running:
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
