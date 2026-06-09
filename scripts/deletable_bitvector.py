"""Backward dense-bit-vector method for counting n-bit base-2 deletable primes.

This is the production algorithm (CPU reference version). It builds each level
from the previous one by enumerating the n-bit primes and checking, for each,
whether deleting some bit lands in the (n-1)-bit deletable-prime set. That set is
held as a dense bit vector over the odd (n-1)-bit numbers, which is the structure
the GPU kernel will use at scale.

Conventions (matching A096235):
- Base case is level 2 = {2, 3} (binary 10, 11). Note 2 is even, so the base
  level is handled explicitly; for levels n >= 3 every deletable prime is odd.
- Deleting a bit must not create a leading zero.

The membership index for an odd m-bit value D is (D - 2^(m-1)) >> 1, into a bit
vector of length 2^(m-2). This is the exact index arithmetic the GPU will use, so
the reference exercises it here.
"""
import numpy as np
from sympy import primerange

BASE_SET = frozenset({2, 3})  # level 2


def level_bitvector(level_set, m):
    """Dense bit vector over odd m-bit numbers for the given set (m >= 3)."""
    size = 1 << (m - 2)  # count of odd m-bit numbers
    bv = np.zeros(size, dtype=bool)
    base = 1 << (m - 1)
    for x in level_set:
        if x & 1:
            bv[(x - base) >> 1] = True
    return bv


def in_level_m(D, m, bv):
    """Membership test for level m (m >= 3) via its odd-only bit vector."""
    base = 1 << (m - 1)
    if D < base or D >= (base << 1):
        return False  # not an m-bit number
    if not (D & 1):
        return False  # levels m >= 3 contain only odd numbers
    return bool(bv[(D - base) >> 1])


def is_deletable(P, m_prev, prev_bv):
    """Is the prime P (with m_prev + 1 bits) a deletable prime?

    True iff deleting some bit of P (no leading zero) lands in level m_prev.
    For m_prev == 2 the lookup is against the explicit base set {2, 3};
    otherwise against the bit vector prev_bv.
    """
    s = bin(P)[2:]
    n = len(s)
    for i in range(n):
        t = s[:i] + s[i + 1:]
        if t[0] == '0':
            continue
        D = int(t, 2)
        if m_prev == 2:
            if D in BASE_SET:
                return True
        else:
            if in_level_m(D, m_prev, prev_bv):
                return True
    return False


def build_levels_bitvector(max_n):
    """Build levels 2..max_n. Returns (counts, sets).

    counts[n] = number of n-bit deletable primes = A096235(n).
    sets[n]   = the actual set (kept for verification at small scale).
    """
    counts = {1: 0, 2: 2}
    sets = {2: set(BASE_SET)}
    for n in range(3, max_n + 1):
        m_prev = n - 1
        prev_bv = level_bitvector(sets[m_prev], m_prev) if m_prev >= 3 else None
        cur = set()
        lo, hi = 1 << (n - 1), 1 << n
        for P in primerange(lo, hi):
            if is_deletable(P, m_prev, prev_bv):
                cur.add(P)
        sets[n] = cur
        counts[n] = len(cur)
    return counts, sets
