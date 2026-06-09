"""GPU bit-vector membership kernel for the deletable-prime search.

Given a batch of n-bit primes and the packed dense bit vector for level n-1
(the (n-1)-bit deletable primes, one bit per odd (n-1)-bit number), the kernel
decides for each prime whether deleting some bit lands in level n-1, i.e.
whether the prime is an n-bit deletable prime.

All arithmetic is 64-bit; no 128-bit needed. The kernel replicates exactly the
CPU reference logic in scripts/deletable_bitvector.py:
- A prime P has n bits, numbered 0 (LSB) to n-1 (MSB), with bit n-1 set.
- Deleting "string position i" (i = 0 is the MSB) removes hardware bit n-1-i.
- Deleting the MSB (i = 0) is invalid if the next bit (n-2) is 0 (leading zero).
- The deleted result D must be an odd (n-1)-bit number to be in level n-1
  (levels >= 3 contain only odd numbers).
- Membership index for odd D is (D - 2^(n-2)) >> 1 into the packed bit vector.

This kernel is for levels n >= 4 (so n-1 >= 3, a pure odd bit-vector level). The
trivial low levels (2 and 3, whose predecessor includes the even base case 2) are
built on the CPU.
"""
import numpy as np
import cupy as cp


_KERNEL_SRC = r"""
extern "C" __global__ void deletable_flags(
    const unsigned long long* __restrict__ primes,
    const int n,                                  // bit length of the primes
    const unsigned int* __restrict__ bitvec,      // packed level n-1 (odd (n-1)-bit)
    const unsigned long long nwords,              // length of bitvec in 32-bit words
    unsigned char* __restrict__ results,
    const int n_primes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_primes) return;

    unsigned long long P = primes[idx];
    int m = n - 1;                                // predecessor level bit length
    unsigned long long base = 1ULL << (m - 1);    // 2^(m-1), low end of m-bit range
    unsigned char del = 0;

    for (int i = 0; i < n; i++) {
        int del_bit = n - 1 - i;                  // hardware bit removed for string pos i

        if (i == 0) {                             // removing the MSB
            if (((P >> (n - 2)) & 1ULL) == 0ULL) continue;  // would leave a leading zero
        }

        unsigned long long high = (P >> (del_bit + 1)) << del_bit;
        unsigned long long low  = P & ((1ULL << del_bit) - 1ULL);
        unsigned long long D = high | low;

        if ((D & 1ULL) == 0ULL) continue;         // even -> not in an odd-only level
        if (D < base || D >= (base << 1)) continue; // not an m-bit number

        unsigned long long off = (D - base) >> 1; // membership index
        unsigned long long word = off >> 5;
        if (word >= nwords) continue;             // safety bound
        unsigned int b = (unsigned int)(off & 31ULL);
        if ((bitvec[word] >> b) & 1u) { del = 1; break; }
    }
    results[idx] = del;
}
"""

_kernel = cp.RawKernel(_KERNEL_SRC, "deletable_flags")


# Production kernel: same membership decision, but instead of returning a flag
# per prime it accumulates the count (atomicAdd) and, optionally, sets the
# deletable prime's bit in the output level-n bit vector (atomicOr). This lets
# the driver stream billions of primes through without transferring per-prime
# results back to the host. It must produce results bit-identical to the flags
# kernel; that is enforced by tests/test_gpu_build.py.
_BUILD_SRC = r"""
extern "C" __global__ void build_level(
    const unsigned long long* __restrict__ primes,
    const int n,
    const unsigned int* __restrict__ prev_bitvec,
    const unsigned long long prev_nwords,
    unsigned int* __restrict__ out_bitvec,        // level-n output (odd n-bit)
    const int write_out,                          // 1 to set output bits, else 0
    unsigned long long* __restrict__ count,       // atomic total
    const int n_primes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_primes) return;

    unsigned long long P = primes[idx];
    int m = n - 1;
    unsigned long long base = 1ULL << (m - 1);
    unsigned char del = 0;

    for (int i = 0; i < n; i++) {
        int del_bit = n - 1 - i;
        if (i == 0) {
            if (((P >> (n - 2)) & 1ULL) == 0ULL) continue;
        }
        unsigned long long high = (P >> (del_bit + 1)) << del_bit;
        unsigned long long low  = P & ((1ULL << del_bit) - 1ULL);
        unsigned long long D = high | low;
        if ((D & 1ULL) == 0ULL) continue;
        if (D < base || D >= (base << 1)) continue;
        unsigned long long off = (D - base) >> 1;
        unsigned long long word = off >> 5;
        if (word >= prev_nwords) continue;
        unsigned int b = (unsigned int)(off & 31ULL);
        if ((prev_bitvec[word] >> b) & 1u) { del = 1; break; }
    }

    if (del) {
        atomicAdd(count, 1ULL);
        if (write_out) {
            unsigned long long out_base = 1ULL << (n - 1);
            unsigned long long out_off = (P - out_base) >> 1;  // P is odd (prime > 2)
            unsigned long long out_word = out_off >> 5;
            atomicOr(&out_bitvec[out_word], 1u << (unsigned int)(out_off & 31ULL));
        }
    }
}
"""

_build_kernel = cp.RawKernel(_BUILD_SRC, "build_level")


# Tiled variant: identical membership decision and count, but the output bit
# vector is a *tile* covering only words [out_word_base, out_word_base +
# out_nwords_local). The caller streams only the primes whose output word falls
# in that tile (one value sub-range of the n-bit range), so the level-n bit
# vector can be built one slab at a time and stitched on the host. This keeps
# peak VRAM at predecessor + one tile instead of predecessor + whole output,
# which is what lets the level-38 build fit comfortably. The bound check is a
# safety net: by construction every streamed prime's word lands in the tile.
# Pinned bit-identical to build_level by tests/test_tiled.py.
_BUILD_TILED_SRC = r"""
extern "C" __global__ void build_level_tiled(
    const unsigned long long* __restrict__ primes,
    const int n,
    const unsigned int* __restrict__ prev_bitvec,
    const unsigned long long prev_nwords,
    unsigned int* __restrict__ out_bitvec,        // tile buffer (local words)
    const unsigned long long out_word_base,       // global word index of tile start
    const unsigned long long out_nwords_local,    // tile size in words
    const int write_out,
    unsigned long long* __restrict__ count,
    const int n_primes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_primes) return;

    unsigned long long P = primes[idx];
    int m = n - 1;
    unsigned long long base = 1ULL << (m - 1);
    unsigned char del = 0;

    for (int i = 0; i < n; i++) {
        int del_bit = n - 1 - i;
        if (i == 0) {
            if (((P >> (n - 2)) & 1ULL) == 0ULL) continue;
        }
        unsigned long long high = (P >> (del_bit + 1)) << del_bit;
        unsigned long long low  = P & ((1ULL << del_bit) - 1ULL);
        unsigned long long D = high | low;
        if ((D & 1ULL) == 0ULL) continue;
        if (D < base || D >= (base << 1)) continue;
        unsigned long long off = (D - base) >> 1;
        unsigned long long word = off >> 5;
        if (word >= prev_nwords) continue;
        unsigned int b = (unsigned int)(off & 31ULL);
        if ((prev_bitvec[word] >> b) & 1u) { del = 1; break; }
    }

    if (del) {
        atomicAdd(count, 1ULL);
        if (write_out) {
            unsigned long long out_base = 1ULL << (n - 1);
            unsigned long long out_off = (P - out_base) >> 1;  // P is odd (prime > 2)
            unsigned long long out_word = out_off >> 5;
            if (out_word >= out_word_base &&
                (out_word - out_word_base) < out_nwords_local) {
                unsigned long long local_word = out_word - out_word_base;
                atomicOr(&out_bitvec[local_word],
                         1u << (unsigned int)(out_off & 31ULL));
            }
        }
    }
}
"""

_build_tiled_kernel = cp.RawKernel(_BUILD_TILED_SRC, "build_level_tiled")


def launch_build_tiled(d_primes, n, d_prev, d_out_tile, out_word_base, d_count,
                       write_out, threads_per_block=256):
    """Launch the tiled build kernel on resident cupy arrays. d_out_tile is the
    tile buffer; out_word_base is the global word index it starts at. Counts go
    to d_count; only output words inside the tile are written."""
    n_primes = int(d_primes.shape[0])
    if n_primes == 0:
        return
    blocks = (n_primes + threads_per_block - 1) // threads_per_block
    _build_tiled_kernel(
        (blocks,),
        (threads_per_block,),
        (d_primes, np.int32(n), d_prev, np.uint64(int(d_prev.shape[0])),
         d_out_tile, np.uint64(int(out_word_base)),
         np.uint64(int(d_out_tile.shape[0])),
         np.int32(1 if write_out else 0), d_count, np.int32(n_primes)),
    )


# Split-predecessor flag kernel: for levels whose predecessor bit vector is too
# big for VRAM, the predecessor is processed one word-range *tile* at a time. For
# each prime, this kernel checks only the deletions whose result word falls in
# the resident tile; if one hits a set bit, it marks the prime's bit in a packed
# flag array (indexed by the prime's streaming ordinal, base_ord + idx) via
# atomicOr. Running it once per predecessor tile, accumulating into the same flag
# array, OR-s "found in any tile" across all tiles. After every tile, popcount of
# the flag array is the level's count. Pinned equivalent to gpu_deletable_flags
# by tests/test_split.py.
_FLAG_SPLIT_SRC = r"""
extern "C" __global__ void flag_split(
    const unsigned long long* __restrict__ primes,
    const int n,
    const unsigned int* __restrict__ pred_tile,       // a word-range tile of level n-1
    const unsigned long long pred_word_base,          // global word index of tile start
    const unsigned long long pred_nwords_local,       // words in this tile
    unsigned int* __restrict__ flags,                 // packed, bit (base_ord+idx) per prime
    const unsigned long long base_ord,                // streaming ordinal of primes[0]
    const int n_primes
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_primes) return;

    unsigned long long P = primes[idx];
    int m = n - 1;
    unsigned long long base = 1ULL << (m - 1);

    for (int i = 0; i < n; i++) {
        int del_bit = n - 1 - i;
        if (i == 0) {
            if (((P >> (n - 2)) & 1ULL) == 0ULL) continue;
        }
        unsigned long long high = (P >> (del_bit + 1)) << del_bit;
        unsigned long long low  = P & ((1ULL << del_bit) - 1ULL);
        unsigned long long D = high | low;
        if ((D & 1ULL) == 0ULL) continue;
        if (D < base || D >= (base << 1)) continue;
        unsigned long long off = (D - base) >> 1;
        unsigned long long word = off >> 5;
        if (word < pred_word_base) continue;
        unsigned long long lw = word - pred_word_base;
        if (lw >= pred_nwords_local) continue;
        unsigned int b = (unsigned int)(off & 31ULL);
        if ((pred_tile[lw] >> b) & 1u) {
            unsigned long long gbit = base_ord + (unsigned long long)idx;
            atomicOr(&flags[(unsigned long long)(gbit >> 5)],
                     1u << (unsigned int)(gbit & 31ULL));
            return;
        }
    }
}
"""

_flag_split_kernel = cp.RawKernel(_FLAG_SPLIT_SRC, "flag_split")


def launch_flag_split(d_primes, n, d_pred_tile, pred_word_base, d_flags, base_ord,
                      threads_per_block=256):
    """Launch the split-predecessor flag kernel on resident cupy arrays. d_flags
    is a packed uint32 array; the bit at (base_ord + prime index) is set if a
    deletion of that prime lands in a set bit of the resident predecessor tile."""
    n_primes = int(d_primes.shape[0])
    if n_primes == 0:
        return
    blocks = (n_primes + threads_per_block - 1) // threads_per_block
    _flag_split_kernel(
        (blocks,),
        (threads_per_block,),
        (d_primes, np.int32(n), d_pred_tile, np.uint64(int(pred_word_base)),
         np.uint64(int(d_pred_tile.shape[0])), d_flags, np.uint64(int(base_ord)),
         np.int32(n_primes)),
    )


def launch_build(d_primes, n, d_prev, d_out, d_count, write_out,
                 threads_per_block=256):
    """Launch the build kernel on already-resident cupy arrays, accumulating
    into d_out (output bit vector) and d_count. Used by the streaming driver so
    billions of primes never round-trip to the host. d_primes, d_prev, d_out,
    d_count are cupy arrays."""
    n_primes = int(d_primes.shape[0])
    if n_primes == 0:
        return
    blocks = (n_primes + threads_per_block - 1) // threads_per_block
    _build_kernel(
        (blocks,),
        (threads_per_block,),
        (d_primes, np.int32(n), d_prev, np.uint64(int(d_prev.shape[0])),
         d_out, np.int32(1 if write_out else 0), d_count, np.int32(n_primes)),
    )


def gpu_build_level(primes, n, prev_packed_bitvec, write_out=True,
                    threads_per_block=256):
    """Run the production kernel on one batch. Returns (count, out_bitvec).

    out_bitvec is the packed level-n bit vector (uint32) if write_out, else None.
    For multi-chunk accumulation the driver keeps the GPU buffers resident; this
    single-call form is for testing and small runs.
    """
    primes = np.asarray(primes, dtype=np.uint64)
    out_nwords = ((1 << (n - 2)) + 31) // 32
    if len(primes) == 0:
        return 0, (np.zeros(out_nwords, dtype=np.uint32) if write_out else None)

    d_primes = cp.asarray(primes)
    d_prev = cp.asarray(prev_packed_bitvec, dtype=cp.uint32)
    d_out = cp.zeros(out_nwords if write_out else 1, dtype=cp.uint32)
    d_count = cp.zeros(1, dtype=cp.uint64)
    blocks = (len(primes) + threads_per_block - 1) // threads_per_block
    _build_kernel(
        (blocks,),
        (threads_per_block,),
        (d_primes, np.int32(n), d_prev, np.uint64(len(prev_packed_bitvec)),
         d_out, np.int32(1 if write_out else 0), d_count, np.int32(len(primes))),
    )
    count = int(d_count.get()[0])
    out = d_out.get() if write_out else None
    return count, out


def pack_bitvector(level_set, m):
    """Pack the odd m-bit members of level_set into a uint32 bit vector.

    Index of odd value x is (x - 2^(m-1)) >> 1. Bit vector covers 2^(m-2) bits.
    """
    nbits = 1 << (m - 2)
    nwords = (nbits + 31) // 32
    bv = np.zeros(nwords, dtype=np.uint32)
    base = 1 << (m - 1)
    for x in level_set:
        if x & 1:
            off = (x - base) >> 1
            bv[off >> 5] |= np.uint32(1) << np.uint32(off & 31)
    return bv


def bitvector_contains(bv, m, D):
    """CPU read-back of the packed bit vector, for testing pack() correctness."""
    base = 1 << (m - 1)
    if D < base or D >= (base << 1) or (D & 1) == 0:
        return False
    off = (D - base) >> 1
    return bool((bv[off >> 5] >> (off & 31)) & 1)


def gpu_deletable_flags(primes, n, prev_packed_bitvec, threads_per_block=256):
    """Return a bool array: True where the n-bit prime is a deletable prime.

    primes: array of n-bit primes (uint64).
    prev_packed_bitvec: uint32 packed bit vector for level n-1.
    """
    primes = np.asarray(primes, dtype=np.uint64)
    if len(primes) == 0:
        return np.zeros(0, dtype=bool)
    d_primes = cp.asarray(primes)
    d_bv = cp.asarray(prev_packed_bitvec, dtype=cp.uint32)
    d_res = cp.zeros(len(primes), dtype=cp.uint8)
    blocks = (len(primes) + threads_per_block - 1) // threads_per_block
    _kernel(
        (blocks,),
        (threads_per_block,),
        (d_primes, np.int32(n), d_bv, np.uint64(len(prev_packed_bitvec)),
         d_res, np.int32(len(primes))),
    )
    return d_res.get().astype(bool)
