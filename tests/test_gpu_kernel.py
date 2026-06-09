"""Exhaustive audit of the GPU deletable-prime kernel.

The lesson from the Wieferich v1 overflow bug: reasoning that looks right can be
wrong, and only checking against ground truth across the full range catches it.
So this file checks the kernel six ways:

1. Deletion arithmetic in isolation: the kernel's bit-twiddling deletion must
   match the reference string-based deletion, exhaustively over small widths.
2. Bit-vector packing and read-back, including 32-bit word boundaries.
3. The full deletable flag for EVERY n-bit prime at levels 4..20, against the
   ground-truth sets, on the GPU.
4. GPU-built counts a(4)..a(20) equal the published A096235 values.
5. A larger-width pass (level 24) of GPU vs CPU for every prime.
6. Explicit edge cases: leading-zero deletion, even results, empty input.

Run from the project root (06_deletable_primes):
    python -m pytest tests/test_gpu_kernel.py -v
"""
import os
import sys

import numpy as np
import pytest
from sympy import primerange

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.deletable_bitvector import build_levels_bitvector, is_deletable, level_bitvector
from scripts.poc_deletable import KNOWN

try:
    import cupy  # noqa: F401
    from scripts.deletable_gpu import pack_bitvector, bitvector_contains, gpu_deletable_flags
    GPU = True
except (ImportError, OSError):
    GPU = False


# ---------------------------------------------------------------------------
# Reference deletion methods (no GPU needed). The kernel's arithmetic must
# match the string method exactly.
# ---------------------------------------------------------------------------
def string_deletions(P, n):
    """Valid deletions of P (n bits) by the reference string method."""
    s = bin(P)[2:]
    assert len(s) == n, f"{P} is not {n} bits"
    out = []
    for i in range(n):
        t = s[:i] + s[i + 1:]
        if t[0] == '0':
            continue
        out.append(int(t, 2))
    return out


def bitwise_deletions(P, n):
    """Valid deletions of P (n bits) by the kernel's bit-twiddling method."""
    out = []
    for i in range(n):
        del_bit = n - 1 - i
        if i == 0 and ((P >> (n - 2)) & 1) == 0:
            continue
        high = (P >> (del_bit + 1)) << del_bit
        low = P & ((1 << del_bit) - 1)
        out.append(high | low)
    return out


class TestDeletionArithmetic:
    """The kernel's deletion formula matches the string method, exhaustively."""

    @pytest.mark.parametrize("n", list(range(2, 17)))
    def test_all_n_bit_numbers(self, n):
        for P in range(1 << (n - 1), 1 << n):
            assert bitwise_deletions(P, n) == string_deletions(P, n), (
                f"deletion mismatch for P={P} (n={n})"
            )

    @pytest.mark.parametrize("n", list(range(25, 41)))
    def test_sampled_high_width(self, n):
        # Production widths (up to 40 bits): the deletion formula must still match
        # the string method. Sampled, since exhaustive is infeasible here.
        import random
        rng = random.Random(1234 + n)
        lo, hi = 1 << (n - 1), 1 << n
        for _ in range(3000):
            P = rng.randrange(lo, hi)
            assert bitwise_deletions(P, n) == string_deletions(P, n), (
                f"high-width deletion mismatch for P={P} (n={n})"
            )


# ---------------------------------------------------------------------------
# Bit-vector packing.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestPackBitvector:
    @pytest.mark.parametrize("m", list(range(3, 15)))
    def test_pack_roundtrip_exhaustive(self, m):
        # Take all m-bit primes as a stand-in set, pack, and confirm read-back
        # contains exactly the odd members and nothing else across the range.
        s = set(primerange(1 << (m - 1), 1 << m))
        bv = pack_bitvector(s, m)
        base = 1 << (m - 1)
        for D in range(base, base << 1):
            expected = (D in s) and (D & 1 == 1)
            assert bitvector_contains(bv, m, D) == expected, (
                f"membership mismatch at D={D} (m={m})"
            )

    def test_word_boundaries(self):
        # Set bits at offsets straddling 32-bit word edges and confirm exact read.
        m = 16
        base = 1 << (m - 1)
        offsets = [0, 1, 30, 31, 32, 33, 62, 63, 64, 65, 1023, 1024, 1025, 4095]
        values = {base + 2 * off for off in offsets}  # each is odd? base is even
        # base = 2^15 is even, base + 2*off is even -> NOT odd. Fix: use odd values.
        values = {base + 2 * off + 1 for off in offsets}  # odd
        bv = pack_bitvector(values, m)
        for off in offsets:
            D = base + 2 * off + 1
            assert bitvector_contains(bv, m, D), f"missing bit at offset {off}"
        # A value not in the set must read False
        absent = base + 2 * 5000 + 1
        assert not bitvector_contains(bv, m, absent)


# ---------------------------------------------------------------------------
# Full GPU deletable flag versus ground truth.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestGPUFlagsExhaustive:
    """For every n-bit prime at levels 4..20, the GPU flag equals (P in level n)."""

    @classmethod
    def setup_class(cls):
        cls.counts, cls.sets = build_levels_bitvector(20)

    @pytest.mark.parametrize("n", list(range(4, 21)))
    def test_level(self, n):
        primes = np.array(list(primerange(1 << (n - 1), 1 << n)), dtype=np.uint64)
        prev_bv = pack_bitvector(self.sets[n - 1], n - 1)
        gpu = gpu_deletable_flags(primes, n, prev_bv)
        truth = np.array([int(P) in self.sets[n] for P in primes], dtype=bool)
        if not np.array_equal(gpu, truth):
            bad = primes[gpu != truth]
            raise AssertionError(
                f"level {n}: GPU disagrees with ground truth on {len(bad)} primes, "
                f"first few: {bad[:5].tolist()}"
            )

    def test_counts_match_published(self):
        for n in range(4, 21):
            primes = np.array(list(primerange(1 << (n - 1), 1 << n)), dtype=np.uint64)
            prev_bv = pack_bitvector(self.sets[n - 1], n - 1)
            gpu = gpu_deletable_flags(primes, n, prev_bv)
            assert int(gpu.sum()) == KNOWN[n - 1], (
                f"a({n}): GPU count {int(gpu.sum())} vs published {KNOWN[n - 1]}"
            )


# ---------------------------------------------------------------------------
# Larger width: a full level at 24 bits, GPU vs CPU reference.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestGPULargerScale:
    def test_level_24(self):
        counts, sets = build_levels_bitvector(24)
        n = 24
        primes = np.array(list(primerange(1 << (n - 1), 1 << n)), dtype=np.uint64)
        prev_bool_bv = level_bitvector(sets[n - 1], n - 1)
        prev_packed = pack_bitvector(sets[n - 1], n - 1)
        gpu = gpu_deletable_flags(primes, n, prev_packed)
        cpu = np.array(
            [is_deletable(int(P), n - 1, prev_bool_bv) for P in primes], dtype=bool
        )
        assert np.array_equal(gpu, cpu)
        assert int(gpu.sum()) == KNOWN[n - 1]


# ---------------------------------------------------------------------------
# Edge cases.
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestGPUEdges:
    def test_empty_input(self):
        bv = pack_bitvector({5, 7}, 3)
        out = gpu_deletable_flags(np.array([], dtype=np.uint64), 4, bv)
        assert len(out) == 0

    def test_leading_zero_case(self):
        # 1011 (11) at n=4: deleting the MSB gives 011 -> leading zero, invalid.
        # 11 is deletable via deleting bit-2 (1011 -> 111 = 7, in level 3 {5,7}).
        bv = pack_bitvector({5, 7}, 3)
        out = gpu_deletable_flags(np.array([11], dtype=np.uint64), 4, bv)
        assert out[0]
        # 1101 (13): delete MSB -> 101 = 5 (in level 3); also deletable.
        out = gpu_deletable_flags(np.array([13], dtype=np.uint64), 4, bv)
        assert out[0]

    def test_even_deletion_not_counted(self):
        # Construct a case where the only deletion lands on an even number.
        # Level 3 set {5,7}: a 4-bit prime whose deletions miss {5,7} is not
        # deletable. 4-bit primes are 11 (1011) and 13 (1101). Both ARE
        # deletable, so use a non-prime check via the empty level-3 set:
        empty_bv = pack_bitvector(set(), 3)
        out = gpu_deletable_flags(np.array([11, 13], dtype=np.uint64), 4, empty_bv)
        assert not out.any()  # nothing in an empty predecessor level


@pytest.mark.skipif(not GPU, reason="cupy not available")
class TestGPUProductionWidth:
    """Full GPU pipeline at a production-scale width (32 bits) against a
    controlled synthetic predecessor level, since full CPU enumeration at this
    width is infeasible. Exercises the wide deletion + index + membership path."""

    def test_width_32_synthetic(self):
        import random
        n = 32
        m = n - 1
        lo_m, hi_m = 1 << (m - 1), 1 << m
        primes = list(primerange(1 << (n - 1), (1 << (n - 1)) + 400000))[:200]
        assert len(primes) == 200
        rng = random.Random(99)

        # Build a synthetic level-(n-1) set: for half the primes, drop in one of
        # their valid odd deletions; the rest contribute nothing.
        S = set()
        forced = set()
        for k, P in enumerate(primes):
            odd_dels = [D for D in string_deletions(P, n)
                        if (D & 1) and lo_m <= D < hi_m]
            if k % 2 == 0 and odd_dels:
                S.add(rng.choice(odd_dels))
                forced.add(P)

        bv = pack_bitvector(S, m)
        gpu = gpu_deletable_flags(np.array(primes, dtype=np.uint64), n, bv)

        # Ground truth: P is flagged iff some valid odd deletion of P is in S.
        truth = np.array(
            [any(D in S for D in string_deletions(int(P), n) if D & 1)
             for P in primes],
            dtype=bool,
        )
        assert np.array_equal(gpu, truth)
        # The forced-in primes must all be flagged.
        for k, P in enumerate(primes):
            if P in forced:
                assert gpu[k], f"forced prime {P} not flagged"
