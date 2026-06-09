"""Streaming level-by-level driver for A096235.

Builds the n-bit deletable-prime levels from the bottom up. Levels 2 and 3 are
trivial and seeded on the host. From level 4 up, each level streams its n-bit
primes through the GPU build kernel in chunks, accumulating the count and the
output bit vector entirely on the GPU. The output bit vector of level n becomes
the predecessor for level n+1.

The final (target) level is built count-only, since we do not need its bit
vector unless we go further. Every completed level is checkpointed so a run can
resume after an interruption.

Prime sources are pluggable:
- primesieve_source: fast C library, for production.
- sympy_source: pure Python, for tests and small runs.

This driver streams; it never holds more than one prime chunk plus the rolling
pair of bit vectors. Memory stays bounded by design.
"""
import json
import os

import numpy as np
import cupy as cp
from sympy import primerange

from scripts.deletable_gpu import (
    pack_bitvector, launch_build, launch_build_tiled, launch_flag_split,
)


def sympy_source(n, chunk_size):
    """Yield numpy uint64 arrays of n-bit primes in windows of `chunk_size`."""
    lo, hi = 1 << (n - 1), 1 << n
    cur = lo
    while cur < hi:
        chunk_hi = min(cur + chunk_size, hi)
        arr = np.array(list(primerange(cur, chunk_hi)), dtype=np.uint64)
        if len(arr):
            yield arr
        cur = chunk_hi


def primesieve_source(n, chunk_size):
    """Yield numpy uint64 arrays of n-bit primes via primesieve."""
    from scripts.sieve_primesieve import primesieve_generate_primes
    lo, hi = 1 << (n - 1), 1 << n
    cur = lo
    while cur < hi:
        chunk_hi = min(cur + chunk_size - 1, hi - 1)
        arr = primesieve_generate_primes(cur, chunk_hi)
        if len(arr):
            yield arr
        cur = chunk_hi + 1


def level3_bitvector_gpu():
    """Level 3 = {5, 7}, the seed predecessor for level 4."""
    return cp.asarray(pack_bitvector({5, 7}, 3), dtype=cp.uint32)


def build_level_tiled_host(n, d_prev, n_tiles, chunk_size, write_out=True,
                           host_out=None):
    """Build level n with the output bit vector split into n_tiles value-range
    tiles, each built on the GPU one at a time and copied into a single host
    bit vector. Peak VRAM is predecessor + one tile, not predecessor + whole
    output. Returns (count, host_bv) where host_bv is a numpy uint32 array (or
    None if write_out is False).

    host_out: optional preallocated writable uint32 array of shape
    (out_nwords_total,) to receive the stitched bit vector. Pass a numpy.memmap
    to back the bit vector with a file (on a roomy drive) instead of RAM, which
    avoids needing a large contiguous host allocation for big levels. If None, a
    plain RAM array is allocated.

    Tiling is by value: tile t owns n-bit numbers [2^(n-1) + t*sub, +sub), which
    maps exactly onto output words [t*tile_nwords, (t+1)*tile_nwords). Each prime
    is streamed in exactly one tile, so the count is exact and every deletable
    prime's output bit lands inside its own tile. Tiles are copied to the host
    in small pieces, so no large contiguous host buffer is ever materialized.
    """
    from scripts.sieve_primesieve import primesieve_chunks

    out_nwords_total = ((1 << (n - 2)) + 31) // 32
    if write_out and out_nwords_total % n_tiles != 0:
        raise ValueError(
            f"n_tiles={n_tiles} does not divide level-{n} output words "
            f"({out_nwords_total}); tiles would not align to word boundaries.")
    tile_nwords = out_nwords_total // n_tiles if write_out else 0
    out_base = 1 << (n - 1)
    sub = (1 << (n - 1)) // n_tiles          # n-bit numbers per tile

    if write_out:
        host_bv = host_out if host_out is not None else \
            np.zeros(out_nwords_total, dtype=np.uint32)
    else:
        host_bv = None
    copy_piece = 1 << 24                      # 16M words (64 MB) per host copy
    d_count = cp.zeros(1, dtype=cp.uint64)
    for t in range(n_tiles):
        lo = out_base + t * sub
        hi = lo + sub - 1                     # inclusive
        out_word_base = t * tile_nwords
        d_tile = cp.zeros(tile_nwords if write_out else 1, dtype=cp.uint32)
        for primes in primesieve_chunks(lo, hi, chunk_size):
            d_primes = cp.asarray(primes, dtype=cp.uint64)
            launch_build_tiled(d_primes, n, d_prev, d_tile, out_word_base,
                               d_count, write_out)
            del d_primes
        cp.cuda.Stream.null.synchronize()
        if write_out:
            for a in range(0, tile_nwords, copy_piece):
                b = min(a + copy_piece, tile_nwords)
                host_bv[out_word_base + a:out_word_base + b] = cp.asnumpy(d_tile[a:b])
        del d_tile
        cp.get_default_memory_pool().free_all_blocks()
    if write_out and isinstance(host_bv, np.memmap):
        host_bv.flush()
    count = int(d_count.get()[0])
    return count, host_bv


def disk_tile_loader(path, pred_nwords, piece=1 << 26):
    """Return a load_tile(t, word_base, tile_nwords) that streams a word-range
    tile of a disk-resident (memmapped) predecessor bit vector into VRAM in
    pieces, so no large contiguous host buffer is needed."""
    mm = np.memmap(path, dtype=np.uint32, mode="r", shape=(pred_nwords,))

    def load(t, word_base, tile_nwords):
        d = cp.empty(tile_nwords, dtype=cp.uint32)
        for a in range(0, tile_nwords, piece):
            b = min(a + piece, tile_nwords)
            d[a:b] = cp.asarray(np.ascontiguousarray(mm[word_base + a:word_base + b]))
        return d

    return load


def popcount_packed(d_flags, piece=1 << 24):
    """Total set bits in a packed uint32 cupy array, summed over host pieces so
    no large contiguous host buffer is needed."""
    total = 0
    nw = int(d_flags.shape[0])
    for a in range(0, nw, piece):
        b = min(a + piece, nw)
        host = cp.asnumpy(d_flags[a:b])
        total += int(np.bitwise_count(host).sum(dtype=np.int64))
    return total


def count_level_split(n, pred_nwords_total, load_tile, n_tiles, chunk_size,
                      n_primes_total):
    """Count level n's deletable primes when the predecessor (level n-1) bit
    vector is too large to hold in VRAM whole. The predecessor is processed in
    n_tiles word-range tiles; each prime is flagged if any of its deletions lands
    in a set bit of any tile.

    load_tile(t, word_base, tile_nwords) must return a cupy uint32 array holding
    predecessor words [word_base, word_base + tile_nwords). n_primes_total is the
    exact number of n-bit primes, used to size the packed flag array. The same
    prime stream is replayed once per tile (it must be deterministic), and the
    flag array accumulates set bits across tiles via atomicOr. Returns the count
    (popcount of the flag array).
    """
    if pred_nwords_total % n_tiles != 0:
        raise ValueError(f"n_tiles={n_tiles} does not divide predecessor words "
                         f"({pred_nwords_total}).")
    tile_nwords = pred_nwords_total // n_tiles
    nflag_words = (n_primes_total + 31) // 32
    d_flags = cp.zeros(nflag_words, dtype=cp.uint32)
    streamed = None
    for t in range(n_tiles):
        word_base = t * tile_nwords
        d_tile = load_tile(t, word_base, tile_nwords)
        base_ord = 0
        for primes in primesieve_source(n, chunk_size):
            d_primes = cp.asarray(primes, dtype=cp.uint64)
            launch_flag_split(d_primes, n, d_tile, word_base, d_flags, base_ord)
            base_ord += len(primes)
            del d_primes
        cp.cuda.Stream.null.synchronize()
        del d_tile
        cp.get_default_memory_pool().free_all_blocks()
        if streamed is not None and base_ord != streamed:
            raise RuntimeError("prime stream not reproducible across tiles "
                               f"({base_ord} vs {streamed})")
        streamed = base_ord
    if streamed != n_primes_total:
        raise RuntimeError(f"streamed {streamed} primes, expected {n_primes_total}")
    return popcount_packed(d_flags)


class DeletableBuilder:
    def __init__(self, source=primesieve_source, chunk_size=10 ** 9, state_dir=None):
        self.source = source
        self.chunk_size = chunk_size
        self.state_dir = state_dir
        if state_dir:
            os.makedirs(state_dir, exist_ok=True)

    # -- checkpointing -------------------------------------------------------
    def _counts_path(self):
        return os.path.join(self.state_dir, "counts.json")

    def _bv_path(self, n):
        return os.path.join(self.state_dir, f"level_{n}.npy")

    def _checkpoint(self, n, counts, bv_host):
        if not self.state_dir:
            return
        with open(self._counts_path(), "w") as f:
            json.dump({str(k): v for k, v in counts.items()}, f, indent=2)
        if bv_host is not None:
            np.save(self._bv_path(n), bv_host)
            # rolling window: drop the level before the previous one
            old = self._bv_path(n - 2)
            if os.path.exists(old):
                os.remove(old)

    def _load_state(self):
        """Return (counts, latest_level_with_bv, d_prev) or None if no state."""
        if not self.state_dir or not os.path.exists(self._counts_path()):
            return None
        with open(self._counts_path()) as f:
            counts = {int(k): v for k, v in json.load(f).items()}
        latest = None
        for n in sorted(counts):
            if os.path.exists(self._bv_path(n)):
                latest = n
        if latest is None:
            return None
        d_prev = cp.asarray(np.load(self._bv_path(latest)), dtype=cp.uint32)
        return counts, latest, d_prev

    # -- building ------------------------------------------------------------
    def build_one_level(self, n, d_prev, write_out):
        """Stream level n through the GPU. Returns (count, d_out or None)."""
        out_nwords = ((1 << (n - 2)) + 31) // 32
        d_out = cp.zeros(out_nwords if write_out else 1, dtype=cp.uint32)
        d_count = cp.zeros(1, dtype=cp.uint64)
        for primes in self.source(n, self.chunk_size):
            d_primes = cp.asarray(primes, dtype=cp.uint64)
            launch_build(d_primes, n, d_prev, d_out, d_count, write_out)
            del d_primes
        cp.cuda.Stream.null.synchronize()
        count = int(d_count.get()[0])
        return count, (d_out if write_out else None)

    def build_to(self, target_n, resume=False):
        """Build levels up to target_n. Returns the counts dict (a(1)..a(target_n))."""
        state = self._load_state() if resume else None
        if state is not None:
            counts, latest, d_prev = state
            start_n = latest + 1
        else:
            counts = {1: 0, 2: 2, 3: 2}
            d_prev = level3_bitvector_gpu()
            start_n = 4

        for n in range(start_n, target_n + 1):
            write_out = (n < target_n)
            count, d_out = self.build_one_level(n, d_prev, write_out)
            counts[n] = count
            self._checkpoint(n, counts, d_out.get() if write_out else None)
            if write_out:
                del d_prev
                d_prev = d_out
        return counts
