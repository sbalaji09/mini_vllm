"""A1 (allocator, block table, mapping, free pool) and B1 (scatter/gather round trip).

The checks live in kv_cache.py's __main__ block; running that block here keeps one copy of them.
"""
import os
import runpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_kv_cache_a1_b1():
    runpy.run_path(os.path.join(ROOT, "kv_cache.py"), run_name="__main__")
