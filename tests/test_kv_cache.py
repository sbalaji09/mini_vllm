"""A1 (allocator, block table, mapping, free pool) and B1 (scatter/gather round trip).

The checks live in kv_cache.py's __main__ block; running that block here keeps one copy of them.
"""
import os
import runpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_kv_cache_a1_b1():
    runpy.run_path(os.path.join(ROOT, "kv_cache.py"), run_name="__main__")


import pytest
import torch

from kv_cache import BLOCK_SIZE, BlockAllocator, BlockTable, PagedKVCache, last_token_slots


class _Layer:
    def __init__(self, keys, values):
        self.keys, self.values = keys, values


class _PromptCache:
    """The two attributes write_prompt reads from an HF DynamicCache."""
    def __init__(self, layers):
        self.layers = layers


def _fragmented_pool(num_blocks=64, n_layers=3, heads=2, dim=8):
    # Allocate and free in an interleaved order so new tables get non-contiguous blocks.
    pool = PagedKVCache(num_blocks, n_layers, heads, dim)
    hold = [pool.new_table() for _ in range(6)]
    for t in hold:
        assert t.reserve(BLOCK_SIZE)
    for t in hold[::2]:
        t.free_all()
    return pool


def _random_prompt(p, n_layers=3, heads=2, dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return _PromptCache([_Layer(torch.randn(1, heads, p, dim, generator=g),
                                torch.randn(1, heads, p, dim, generator=g)) for _ in range(n_layers)])


@pytest.mark.parametrize("p", [1, 15, 16, 17, 50])
def test_write_prompt_matches_per_token_scatter(p):
    cache = _random_prompt(p)
    old, new = _fragmented_pool(), _fragmented_pool()
    t_old, t_new = old.new_table(), new.new_table()
    for pos in range(p):
        k = torch.stack([layer.keys[0, :, pos, :] for layer in cache.layers])
        v = torch.stack([layer.values[0, :, pos, :] for layer in cache.layers])
        assert old.scatter_token(t_old, k, v)
    assert new.write_prompt(t_new, cache)
    assert (t_new.block_ids, t_new.length) == (t_old.block_ids, t_old.length)
    for l in range(3):
        assert torch.equal(new.k_pool[l], old.k_pool[l])
        assert torch.equal(new.v_pool[l], old.v_pool[l])


def test_reserve_is_all_or_nothing():
    alloc = BlockAllocator(3)
    t = BlockTable(alloc)
    assert t.reserve(20)                       # 2 blocks
    assert (len(t.block_ids), t.length, alloc.num_free()) == (2, 20, 1)
    assert not t.reserve(BLOCK_SIZE * 2)       # needs 2 more, only 1 free
    assert (len(t.block_ids), t.length, alloc.num_free()) == (2, 20, 1)
    assert t.reserve(12)                       # fills block 2 exactly, then 1 more block
    assert (len(t.block_ids), t.length, alloc.num_free()) == (2, 32, 1)
    assert t.reserve(1)
    assert (len(t.block_ids), t.length, alloc.num_free()) == (3, 33, 0)


def test_write_prompt_refuses_when_pool_is_short():
    pool = PagedKVCache(2, 3, 2, 8)
    t = pool.new_table()
    before = [x.clone() for x in pool.k_pool]
    assert not pool.write_prompt(t, _random_prompt(40))   # needs 3 blocks
    assert (t.block_ids, t.length, pool.allocator.num_free()) == ([], 0, 2)
    assert all(torch.equal(a, b) for a, b in zip(before, pool.k_pool))


def test_last_token_slots_match_block_table_physical():
    pool = _fragmented_pool()
    tables = [pool.new_table() for _ in range(4)]
    for t, n in zip(tables, (1, 16, 17, 40)):
        assert t.reserve(n)
    width = max(len(t.block_ids) for t in tables)
    bt = torch.tensor([t.block_ids + [0] * (width - len(t.block_ids)) for t in tables], dtype=torch.int32)
    seq_lens = torch.tensor([t.length for t in tables], dtype=torch.int32)
    blk, off = last_token_slots(bt, seq_lens)
    assert [(int(b), int(o)) for b, o in zip(blk, off)] == [t.physical(t.length - 1) for t in tables]


def _left_padded(caches):
    """Stack single-prompt caches into one left-padded batch, like a padded HF prefill.
    Pad positions get garbage so a write that reads them shows up as a mismatch."""
    L = max(c.layers[0].keys.shape[-2] for c in caches)
    layers = []
    for l in range(len(caches[0].layers)):
        ks, vs = [], []
        for c in caches:
            k, v = c.layers[l].keys, c.layers[l].values
            pad = torch.full((1, k.shape[1], L - k.shape[2], k.shape[3]), 1e6)
            ks.append(torch.cat([pad, k], 2))
            vs.append(torch.cat([pad, v], 2))
        layers.append(_Layer(torch.cat(ks), torch.cat(vs)))
    return _PromptCache(layers)


def test_write_prompts_batched_matches_one_at_a_time():
    lens = [17, 1, 40, 16]
    caches = [_random_prompt(p, seed=i) for i, p in enumerate(lens)]
    one, many = _fragmented_pool(), _fragmented_pool()
    t_one = [one.new_table() for _ in lens]
    for t, c in zip(t_one, caches):
        assert one.write_prompt(t, c)
    t_many = [many.new_table() for _ in lens]
    assert many.write_prompts(t_many, _left_padded(caches), lens)
    assert [(t.block_ids, t.length) for t in t_many] == [(t.block_ids, t.length) for t in t_one]
    for l in range(3):
        assert torch.equal(many.k_pool[l], one.k_pool[l])
        assert torch.equal(many.v_pool[l], one.v_pool[l])


def test_write_prompts_packed_matches_one_at_a_time():
    """packed=True: every prompt's K/V back to back in row 0 of one [1, H, sum(lens), D] cache."""
    lens = [17, 1, 40, 16]
    caches = [_random_prompt(p, seed=i) for i, p in enumerate(lens)]
    packed = _PromptCache([_Layer(torch.cat([c.layers[l].keys for c in caches], 2),
                                  torch.cat([c.layers[l].values for c in caches], 2)) for l in range(3)])
    one, many = _fragmented_pool(), _fragmented_pool()
    t_one = [one.new_table() for _ in lens]
    for t, c in zip(t_one, caches):
        assert one.write_prompt(t, c)
    t_many = [many.new_table() for _ in lens]
    assert many.write_prompts(t_many, packed, lens, packed=True)
    assert [(t.block_ids, t.length) for t in t_many] == [(t.block_ids, t.length) for t in t_one]
    for l in range(3):
        assert torch.equal(many.k_pool[l], one.k_pool[l])
        assert torch.equal(many.v_pool[l], one.v_pool[l])


def test_write_prompts_is_all_or_nothing():
    pool = PagedKVCache(4, 3, 2, 8)
    lens = [20, 40]                            # 2 + 3 blocks, only 4 exist
    tables = [pool.new_table() for _ in lens]
    caches = [_random_prompt(p, seed=i) for i, p in enumerate(lens)]
    assert not pool.write_prompts(tables, _left_padded(caches), lens)
    assert [(t.block_ids, t.length) for t in tables] == [([], 0), ([], 0)]
    assert pool.allocator.num_free() == 4


def test_refcounted_free_returns_block_only_at_zero():
    alloc = BlockAllocator(2)
    b = alloc.allocate()
    alloc.share([b])
    alloc.free([b])
    assert alloc.num_free() == 1            # still referenced once
    alloc.free([b])
    assert alloc.num_free() == 2
    with pytest.raises(AssertionError):
        alloc.free([b])                     # double free


@pytest.mark.parametrize("p", [16, 40])     # tail of 0 tokens and of 8 tokens
def test_fork_shares_full_blocks_and_copies_the_tail(p):
    pool = _fragmented_pool()
    parent = pool.new_table()
    assert pool.write_prompt(parent, _random_prompt(p))
    free0 = pool.allocator.num_free()
    children = pool.fork(parent, 3)
    n_full, tail = divmod(p, BLOCK_SIZE)
    assert pool.allocator.num_free() == free0 - (3 if tail else 0)
    for c in children:
        assert c.length == p
        assert c.block_ids[:n_full] == parent.block_ids[:n_full]
        if tail:
            assert c.block_ids[-1] != parent.block_ids[-1]
            for l in range(3):
                src, dst = parent.block_ids[-1], c.block_ids[-1]
                assert torch.equal(pool.k_pool[l][dst, :, :tail], pool.k_pool[l][src, :, :tail])
                assert torch.equal(pool.v_pool[l][dst, :, :tail], pool.v_pool[l][src, :, :tail])
    assert len({c.block_ids[-1] for c in children} | {parent.block_ids[-1]}) == (4 if tail else 1)


def test_child_writes_never_touch_shared_blocks():
    pool = _fragmented_pool()
    parent = pool.new_table()
    assert pool.write_prompt(parent, _random_prompt(40))
    before = [x.clone() for x in pool.k_pool]
    (child,) = pool.fork(parent, 1)
    for _ in range(30):                       # grow the child past its copied tail block
        assert child.append_token()
        blk, off = child.physical(child.length - 1)
        for l in range(3):
            pool.k_pool[l][blk, :, off, :] = 99.0
    for b in parent.block_ids:
        for l in range(3):
            assert torch.equal(pool.k_pool[l][b], before[l][b])


def test_freeing_a_forked_group_in_any_order_returns_every_block():
    pool = _fragmented_pool()
    free0 = pool.allocator.num_free()
    parent = pool.new_table()
    assert pool.write_prompt(parent, _random_prompt(40))
    children = pool.fork(parent, 4)
    for c in children:
        assert c.reserve(20)
    for t in [children[1], parent, children[3], children[0], children[2]]:
        t.free_all()
    assert pool.allocator.num_free() == free0


def test_fork_is_all_or_nothing_when_tail_blocks_run_out():
    pool = PagedKVCache(4, 3, 2, 8)
    parent = pool.new_table()
    assert pool.write_prompt(parent, _random_prompt(40))      # 3 blocks, 1 free
    assert pool.fork(parent, 2) is None                        # needs 2 tail copies
    assert pool.allocator.num_free() == 1
    assert pool.fork(parent, 1) is not None
