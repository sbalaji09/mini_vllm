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
