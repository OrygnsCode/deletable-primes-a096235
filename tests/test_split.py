"""Audit of the split-predecessor count path (the new machinery for a(40)+).

When the predecessor bit vector is too large for VRAM, a level is counted by
processing the predecessor one word-range tile at a time and OR-ing a per-prime
"found" flag across tiles. For this to be trustworthy it must equal the
single-shot path exactly, including the OR-across-tiles logic (a prime whose only
qualifying deletion lands in a later tile must still be counted) and the
ordinal bookkeeping across many streamed chunks.

1. count_level_split must equal the published value for several levels and tile
   counts (1, 2, 4), proving tiling and OR-accumulation are correct.
2. It must be invariant to chunk size (ordinal bookkeeping across chunks).
3. The per-prime found-set must be bit-identical to the non-split flags kernel.
4. Tile counts that don't divide the predecessor must be rejected.

Run from the project root (06_deletable_primes):
    python -m pytest tests/test_split.py -v
"""
import os
import sys

import numpy as np
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.poc_deletable import KNOWN

try:
    import cupy as cp
    from scripts.deletable_gpu import gpu_deletable_flags, launch_flag_split
    from scripts.deletable_driver import (
        DeletableBuilder, count_level_split, level3_bitvector_gpu,
        primesieve_source,
    )
    from scripts.sieve_primesieve import (
        primesieve_generate_primes, primesieve_count,
    )
    GPU = True
except (ImportError, OSError):
    GPU = False

pytestmark = pytest.mark.skipif(not GPU, reason="cupy / primesieve not available")


def _prev_bitvec_for(n):
    """Resident cupy bit vector for level n-1, built via the normal path."""
    b = DeletableBuilder(source=primesieve_source, chunk_size=1 << 20)
    d_prev = level3_bitvector_gpu()
    for lvl in range(4, n):
        _, d_prev = b.build_one_level(lvl, d_prev, write_out=True)
    return d_prev


def _vram_loader(d_pred):
    """load_tile that slices an in-VRAM predecessor (mimics a disk tile load)."""
    def load(t, word_base, tile_nwords):
        return d_pred[word_base:word_base + tile_nwords].copy()
    return load


def _nprimes(n):
    return primesieve_count(1 << (n - 1), (1 << n) - 1)


class TestSplitCountMatches:
    @pytest.mark.parametrize("n,tiles", [
        (16, 1), (16, 2), (16, 4),
        (20, 1), (20, 2), (20, 4),
        (24, 2), (24, 4), (24, 8),
    ])
    def test_count(self, n, tiles):
        d_prev = _prev_bitvec_for(n)
        count = count_level_split(n, int(d_prev.shape[0]), _vram_loader(d_prev),
                                  tiles, 1 << 18, _nprimes(n))
        assert count == KNOWN[n - 1], (
            f"a({n}) split x{tiles}: {count} vs published {KNOWN[n-1]}"
        )


class TestSplitChunkInvariant:
    @pytest.mark.parametrize("chunk", [1 << 14, 1 << 17, 1 << 20])
    def test_chunk_sizes_agree(self, chunk):
        n = 22
        d_prev = _prev_bitvec_for(n)
        count = count_level_split(n, int(d_prev.shape[0]), _vram_loader(d_prev),
                                  4, chunk, _nprimes(n))
        assert count == KNOWN[n - 1]


class TestSplitFoundSetIdentical:
    def test_per_prime_bits_match_nonsplit(self):
        # The OR-across-tiles found-set must equal the single-shot flags kernel,
        # bit for bit, in prime-ordinal order.
        n, tiles, chunk = 20, 2, 1 << 16
        d_prev = _prev_bitvec_for(n)
        n_primes = _nprimes(n)

        pred_nwords = int(d_prev.shape[0])
        tile_nwords = pred_nwords // tiles
        nflag_words = (n_primes + 31) // 32
        d_flags = cp.zeros(nflag_words, dtype=cp.uint32)
        for t in range(tiles):
            word_base = t * tile_nwords
            d_tile = d_prev[word_base:word_base + tile_nwords].copy()
            base_ord = 0
            for primes in primesieve_source(n, chunk):
                d_primes = cp.asarray(primes, dtype=cp.uint64)
                launch_flag_split(d_primes, n, d_tile, word_base, d_flags, base_ord)
                base_ord += len(primes)
            del d_tile
        split_bits = np.unpackbits(cp.asnumpy(d_flags).view(np.uint8),
                                   bitorder="little")[:n_primes].astype(bool)

        all_primes = primesieve_generate_primes(1 << (n - 1), (1 << n) - 1)
        nonsplit = gpu_deletable_flags(all_primes, n, d_prev.get())

        assert len(split_bits) == len(nonsplit) == n_primes
        assert np.array_equal(split_bits, nonsplit), (
            f"{int((split_bits != nonsplit).sum())} primes disagree between "
            "split and non-split"
        )
        assert int(split_bits.sum()) == KNOWN[n - 1]


class TestSplitGuard:
    def test_nondividing_tilecount_rejected(self):
        d_prev = _prev_bitvec_for(20)
        with pytest.raises(ValueError):
            count_level_split(20, int(d_prev.shape[0]), _vram_loader(d_prev),
                              3, 1 << 18, _nprimes(20))
