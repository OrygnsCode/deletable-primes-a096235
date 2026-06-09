"""Audit of the production build kernel (count + write output bit vector).

The production kernel does more than the verified flags kernel: it counts via
atomicAdd and sets output bits via atomicOr. Those atomics and the output-level
index arithmetic are new bug surface. This file pins the production kernel to
the already-verified flags kernel and to ground truth:

1. Production count and output bit vector match the flags kernel exactly,
   levels 4..20.
2. Counts match published a(4)..a(20).
3. Chaining: feeding the production output bit vector back in as the next
   level's predecessor reproduces every term. This proves the output format is
   reusable, which is what the driver relies on.
4. count-only mode (write_out=False) gives the right count.
5. A larger width (24) pass.
6. Atomic stability across reruns.

Run from the project root (06_deletable_primes):
    python -m pytest tests/test_gpu_build.py -v
"""
import os
import sys

import numpy as np
import pytest
from sympy import primerange

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.deletable_bitvector import build_levels_bitvector
from scripts.poc_deletable import KNOWN

try:
    import cupy  # noqa: F401
    from scripts.deletable_gpu import (
        pack_bitvector, gpu_deletable_flags, gpu_build_level,
    )
    GPU = True
except (ImportError, OSError):
    GPU = False


def n_bit_primes(n):
    return np.array(list(primerange(1 << (n - 1), 1 << n)), dtype=np.uint64)


@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestBuildVsFlags:
    """Production kernel == flags kernel, count and output bit vector both."""

    @classmethod
    def setup_class(cls):
        cls.counts, cls.sets = build_levels_bitvector(20)

    @pytest.mark.parametrize("n", list(range(4, 21)))
    def test_count_and_bitvector(self, n):
        primes = n_bit_primes(n)
        prev = pack_bitvector(self.sets[n - 1], n - 1)

        flags = gpu_deletable_flags(primes, n, prev)
        count, out = gpu_build_level(primes, n, prev, write_out=True)

        # count matches the flag sum
        assert count == int(flags.sum()), f"level {n}: count {count} vs flags {int(flags.sum())}"
        # output bit vector matches one built from the flagged primes
        expected_out = pack_bitvector(set(int(p) for p in primes[flags]), n)
        assert np.array_equal(out, expected_out), f"level {n}: output bit vector differs"

    def test_counts_match_published(self):
        for n in range(4, 21):
            primes = n_bit_primes(n)
            prev = pack_bitvector(self.sets[n - 1], n - 1)
            count, _ = gpu_build_level(primes, n, prev, write_out=False)
            assert count == KNOWN[n - 1], f"a({n}): {count} vs published {KNOWN[n - 1]}"


@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestBuildChaining:
    """Feed the production output bit vector back in as the next predecessor.

    This is the exact pattern the driver uses. Starting from level 3 = {5, 7},
    every subsequent level is built only from the previous level's GPU output.
    """

    def test_chain_to_24(self):
        prev = pack_bitvector({5, 7}, 3)  # level 3
        for n in range(4, 25):
            primes = n_bit_primes(n)
            count, out = gpu_build_level(primes, n, prev, write_out=True)
            assert count == KNOWN[n - 1], (
                f"chained a({n}): {count} vs published {KNOWN[n - 1]}"
            )
            prev = out  # the GPU output becomes the next predecessor


@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestBuildModes:
    @classmethod
    def setup_class(cls):
        cls.counts, cls.sets = build_levels_bitvector(16)

    def test_count_only_matches(self):
        for n in range(4, 17):
            primes = n_bit_primes(n)
            prev = pack_bitvector(self.sets[n - 1], n - 1)
            c_only, out_none = gpu_build_level(primes, n, prev, write_out=False)
            c_full, _ = gpu_build_level(primes, n, prev, write_out=True)
            assert out_none is None
            assert c_only == c_full == KNOWN[n - 1]

    def test_empty_input(self):
        prev = pack_bitvector({5, 7}, 3)
        count, out = gpu_build_level(np.array([], dtype=np.uint64), 4, prev, write_out=True)
        assert count == 0
        assert not out.any()


@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestBuildLargerScaleAndStability:
    def test_level_24(self):
        counts, sets = build_levels_bitvector(24)
        primes = n_bit_primes(24)
        prev = pack_bitvector(sets[23], 23)
        count, out = gpu_build_level(primes, 24, prev, write_out=True)
        assert count == KNOWN[23]
        expected = pack_bitvector(sets[24], 24)
        assert np.array_equal(out, expected)

    def test_atomic_stability(self):
        # Re-running the same batch must give the identical count every time
        # (atomic accumulation is order-independent for a sum).
        counts, sets = build_levels_bitvector(18)
        primes = n_bit_primes(18)
        prev = pack_bitvector(sets[17], 17)
        results = {gpu_build_level(primes, 18, prev, write_out=True)[0] for _ in range(5)}
        assert results == {KNOWN[17]}
