"""Phase 1: the production bit-vector method must agree with the published
values and with the independent forward POC method, counts and sets both.

This is the small-scale correctness gate before any GPU work. If the
bit-vector method does not reproduce known values and match the forward
method's actual sets, it is wrong and does not proceed.

Run from the project root (06_deletable_primes):
    python -m pytest tests/test_bitvector.py -v
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.deletable_bitvector import build_levels_bitvector
from scripts.poc_deletable import forward_levels, KNOWN


# Build once at module load; reused by the tests below.
BV_MAX = 24
FWD_MAX = 22
_bv_counts, _bv_sets = build_levels_bitvector(BV_MAX)
_fwd_counts, _fwd_sets = forward_levels(FWD_MAX)


class TestBitvectorVsPublished:
    """Bit-vector counts match the published A096235 values."""

    def test_all_counts_to_24(self):
        for n in range(2, BV_MAX + 1):
            assert _bv_counts[n] == KNOWN[n - 1], (
                f"a({n}): bit-vector {_bv_counts[n]} vs published {KNOWN[n - 1]}"
            )

    def test_a1_is_zero(self):
        assert _bv_counts.get(1, 0) == 0


class TestBitvectorVsForward:
    """Bit-vector method matches the independent forward method, sets included."""

    def test_sets_identical(self):
        for n in range(2, FWD_MAX + 1):
            assert _bv_sets[n] == _fwd_sets[n], (
                f"level {n}: bit-vector set differs from forward-method set"
            )

    def test_counts_identical(self):
        for n in range(2, FWD_MAX + 1):
            assert _bv_counts[n] == _fwd_counts[n]


class TestBitvectorEdges:
    """Base case and small known sets are exactly right."""

    def test_base_level(self):
        assert _bv_sets[2] == {2, 3}

    def test_level_3(self):
        assert _bv_sets[3] == {5, 7}

    def test_level_4(self):
        # 4-bit deletable primes: 11 (1011) and 13 (1101). a(4) = 2.
        assert _bv_counts[4] == 2

    def test_known_small_membership(self):
        # 1093 is an 11-bit prime and a famous deletable prime; confirm it
        # appears at level 11 (a(11) = 49).
        assert _bv_counts[11] == 49
