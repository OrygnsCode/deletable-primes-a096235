"""Audit of the tiled output build (the VRAM-robust path used to re-verify a(39)).

The tiled build splits level n's output bit vector into value-range tiles, builds
each on the GPU one at a time, and stitches them in host RAM. For it to be a
trustworthy *independent* re-derivation it must be provably equivalent to the
already-tested production kernel:

1. The stitched bit vector must be byte-for-byte identical to the non-tiled
   production-kernel output, for several levels and several tile counts.
2. The tiled count must equal the non-tiled count and the published value.
3. A tiled bit vector, used as the predecessor for the next level, must give the
   published next count (so the stitched product is usable downstream).
4. Count-only tiling (no output) must still count exactly.
5. Tile counts that don't align to word boundaries must be rejected, not
   silently miscomputed.

Run from the project root (06_deletable_primes):
    python -m pytest tests/test_tiled.py -v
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
    from scripts.deletable_gpu import gpu_build_level
    from scripts.deletable_driver import (
        DeletableBuilder, build_level_tiled_host, level3_bitvector_gpu,
        primesieve_source,
    )
    from scripts.sieve_primesieve import primesieve_generate_primes
    GPU = True
except (ImportError, OSError):
    GPU = False

pytestmark = pytest.mark.skipif(not GPU, reason="cupy / primesieve not available")


def _prev_bitvec_for(n):
    """Resident cupy bit vector for level n-1 (predecessor of level n), built
    via the normal (non-tiled) production path."""
    b = DeletableBuilder(source=primesieve_source, chunk_size=1 << 20)
    d_prev = level3_bitvector_gpu()              # level 3
    for lvl in range(4, n):                       # build up to level n-1
        _, d_prev = b.build_one_level(lvl, d_prev, write_out=True)
    return d_prev


def _nontiled(n, d_prev):
    """Reference: build level n in one shot with the production kernel."""
    primes = primesieve_generate_primes(1 << (n - 1), (1 << n) - 1)
    return gpu_build_level(primes, n, d_prev.get(), write_out=True)


class TestTiledEqualsNonTiled:
    @pytest.mark.parametrize("n,tiles", [
        (12, 1), (12, 2), (12, 4),
        (16, 2), (16, 4), (16, 8),
        (20, 2), (20, 4), (20, 8),
        (24, 2), (24, 4),
    ])
    def test_bitvector_identical(self, n, tiles):
        d_prev = _prev_bitvec_for(n)
        count_nt, bv_nt = _nontiled(n, d_prev)
        count_t, bv_t = build_level_tiled_host(n, d_prev, n_tiles=tiles,
                                               chunk_size=1 << 18)
        assert count_t == count_nt, f"a({n}) tiled {count_t} vs non-tiled {count_nt}"
        assert count_t == KNOWN[n - 1], f"a({n}) {count_t} vs published {KNOWN[n-1]}"
        assert bv_t.shape == bv_nt.shape
        assert np.array_equal(bv_t, bv_nt), (
            f"level {n}, {tiles} tiles: stitched bit vector differs from "
            f"non-tiled ({int((bv_t != bv_nt).sum())} words differ)"
        )


class TestMemmapBacking:
    @pytest.mark.parametrize("n,tiles", [(16, 4), (20, 4), (24, 2)])
    def test_memmap_matches_ram(self, n, tiles, tmp_path):
        d_prev = _prev_bitvec_for(n)
        count_ram, bv_ram = build_level_tiled_host(n, d_prev, n_tiles=tiles,
                                                   chunk_size=1 << 18)
        out_nwords = ((1 << (n - 2)) + 31) // 32
        path = str(tmp_path / f"level_{n}.bin")
        mm = np.memmap(path, dtype=np.uint32, mode="w+", shape=(out_nwords,))
        count_mm, bv_mm = build_level_tiled_host(n, d_prev, n_tiles=tiles,
                                                 chunk_size=1 << 18, host_out=mm)
        assert count_mm == count_ram == KNOWN[n - 1]
        assert bv_mm is mm                      # wrote into the provided buffer
        assert np.array_equal(np.asarray(bv_mm), bv_ram)
        # Re-open from disk to confirm it persisted correctly.
        del mm, bv_mm
        reopened = np.memmap(path, dtype=np.uint32, mode="r", shape=(out_nwords,))
        assert np.array_equal(np.asarray(reopened), bv_ram)


class TestTiledChainsDownstream:
    def test_tiled_bv_as_predecessor(self):
        # Build level 20 with 4 tiles, then use the stitched bv to build level 21.
        d_prev20 = _prev_bitvec_for(20)
        _, bv20 = build_level_tiled_host(20, d_prev20, n_tiles=4, chunk_size=1 << 18)
        d_bv20 = cp.asarray(bv20, dtype=cp.uint32)
        primes21 = primesieve_generate_primes(1 << 20, (1 << 21) - 1)
        count21, _ = gpu_build_level(primes21, 21, d_bv20.get(), write_out=False)
        assert count21 == KNOWN[20], f"a(21) from tiled-20 prev: {count21} vs {KNOWN[20]}"


class TestCountOnlyTiling:
    @pytest.mark.parametrize("n,tiles", [(18, 2), (18, 4), (22, 4)])
    def test_count_only(self, n, tiles):
        d_prev = _prev_bitvec_for(n)
        count, bv = build_level_tiled_host(n, d_prev, n_tiles=tiles,
                                           chunk_size=1 << 18, write_out=False)
        assert bv is None
        assert count == KNOWN[n - 1], f"a({n}) count-only tiled {count} vs {KNOWN[n-1]}"


class TestTileAlignmentGuard:
    def test_misaligned_tilecount_rejected(self):
        d_prev = _prev_bitvec_for(12)
        # level 12 has 2^10/32 = 32 output words; 3 does not divide 32.
        with pytest.raises(ValueError):
            build_level_tiled_host(12, d_prev, n_tiles=3, chunk_size=1 << 18)
