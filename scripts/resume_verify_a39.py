"""Resume a(39) verification from the on-disk level-38 bit vector.

The disk-tiled verify run (verify_a39.py) builds the level-38 bit vector into a
memmap on a roomy drive, then counts a(39) against it. If that count step is
interrupted, the 8 GiB level-38 file is still valid, so there is no need to
rebuild levels 4..38 (~3 minutes). This script resumes from that file.

It adds an independent cross-check the full run does not: the number of SET BITS
in the level-38 bit vector must equal a(38) = 1,461,801,309, because every set
bit marks one 38-bit deletable prime. That popcount is computed directly from
the bits, with no relation to the atomicAdd counter the build used, so agreement
confirms the stored bit vector is internally consistent. Then a(39) is counted
with the flags kernel and checked against the recorded value.

    python scripts/resume_verify_a39.py [path_to_level38.bin]
"""
import os
import sys
import time

import numpy as np
import cupy as cp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.deletable_driver import primesieve_source
from scripts.deletable_gpu import gpu_deletable_flags
from scripts.poc_deletable import KNOWN

TILE_LEVEL = 38
CHUNK_SIZE = 1 << 26
RECORDED_A39 = 2870837690
A38 = KNOWN[37]                       # 1461801309
DEFAULT_PATH = os.path.join(
    os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work"),
    "level38_verify.bin")
PIECE = 1 << 26                        # words per piece (256 MB)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    out_nwords = ((1 << (TILE_LEVEL - 2)) + 31) // 32
    expected_bytes = out_nwords * 4
    if not os.path.exists(path):
        print(f"level-38 file not found: {path}")
        print("Run scripts/verify_a39.py to build it first.")
        return 1
    size = os.path.getsize(path)
    if size != expected_bytes:
        print(f"size mismatch: {size} bytes, expected {expected_bytes}")
        return 1
    print(f"level-38 bit vector: {path} ({size / (1<<30):.0f} GiB)")

    mm = np.memmap(path, dtype=np.uint32, mode="r", shape=(out_nwords,))

    # Cross-check 1: popcount of the stored bit vector must equal a(38).
    t0 = time.perf_counter()
    popcount = 0
    for a in range(0, out_nwords, PIECE):
        b = min(a + PIECE, out_nwords)
        popcount += int(np.bitwise_count(mm[a:b]).sum(dtype=np.int64))
    print(f"set bits in level 38 : {popcount}")
    print(f"published a(38)      : {A38}")
    pop_ok = (popcount == A38)
    print(f"popcount == a(38)    : {pop_ok}   ({time.perf_counter()-t0:.1f}s)")
    if not pop_ok:
        print("\nABORTED: stored level-38 bit vector is not internally consistent.")
        return 2

    # Stream the bit vector into VRAM in pieces (no big contiguous host buffer).
    free, _ = cp.cuda.runtime.memGetInfo()
    print(f"VRAM free {free/(1<<30):.1f} GiB; uploading level 38 ({out_nwords*4/(1<<30):.0f} GiB)")
    d_bv38 = cp.empty(out_nwords, dtype=cp.uint32)
    for a in range(0, out_nwords, PIECE):
        b = min(a + PIECE, out_nwords)
        d_bv38[a:b] = cp.asarray(np.ascontiguousarray(mm[a:b]))
    del mm

    # Count a(39) with the flags kernel (host-summed).
    t0 = time.perf_counter()
    count39 = 0
    for primes in primesieve_source(39, CHUNK_SIZE):
        flags = gpu_deletable_flags(primes, 39, d_bv38)
        count39 += int(flags.sum())
    dt = time.perf_counter() - t0

    match = (count39 == RECORDED_A39)
    verdict = pop_ok and match
    print()
    print(f"a(39) this run   : {count39}   ({dt:.1f}s)")
    print(f"a(39) recorded   : {RECORDED_A39}")
    print(f"MATCH            : {match}")
    print(f"\nVERIFICATION {'PASSED' if verdict else 'FAILED'}")
    return 0 if verdict else 3


if __name__ == "__main__":
    sys.exit(main())
