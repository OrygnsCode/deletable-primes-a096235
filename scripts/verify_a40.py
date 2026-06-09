"""Independent re-count of a(40) to confirm the first count before submission.

build_a40.py counted a(40) by reading the level-39 bit vector in 2 tiles
(chunk 1<<27). This re-count reads the same gated level-39 bit vector but with a
different tiling (4 tiles, so 4 passes and different split boundaries) and a
different chunk size (1<<26). The level-39 bit vector itself is already confirmed
(it reproduces a(39) by both its build count and its popcount), so this isolates
the count path: if a(40) is independent of tiling and chunking, the two counts
agree.

    python scripts/verify_a40.py
"""
import os
import sys
import time

import cupy as cp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.deletable_driver import count_level_split, disk_tile_loader
from scripts.sieve_primesieve import primesieve_count

RECORDED_A40 = 5641906707
N_TILES = 4                      # build_a40 used 2; different boundaries + passes
CHUNK_SIZE = 1 << 26             # build_a40 used 1<<27
WORK = os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work")
L39_PATH = os.path.join(WORK, "level39.bin")


def main():
    l39_nwords = ((1 << 37) + 31) // 32          # 2^32 words (16 GiB)
    if not os.path.exists(L39_PATH):
        print(f"level-39 file missing: {L39_PATH} (run build_a40.py first)")
        return 1
    if os.path.getsize(L39_PATH) != l39_nwords * 4:
        print(f"size mismatch on {L39_PATH}")
        return 1

    n_primes_40 = primesieve_count(1 << 39, (1 << 40) - 1)
    free, _ = cp.cuda.runtime.memGetInfo()
    print(f"VRAM free {free/(1<<30):.1f} GiB")
    print(f"re-counting a(40): level 39 from disk, {N_TILES} tiles, "
          f"chunk {CHUNK_SIZE}, {n_primes_40} primes of 40 bits")
    sys.stdout.flush()

    t0 = time.perf_counter()
    a40 = count_level_split(40, l39_nwords, disk_tile_loader(L39_PATH, l39_nwords),
                            N_TILES, CHUNK_SIZE, n_primes_40)
    dt = time.perf_counter() - t0

    match = (a40 == RECORDED_A40)
    print(f"\na(40) this run : {a40}   ({dt:.1f}s)")
    print(f"a(40) recorded : {RECORDED_A40}")
    print(f"MATCH          : {match}")
    print(f"\nA(40) VERIFICATION {'PASSED' if match else 'FAILED'}")
    return 0 if match else 3


if __name__ == "__main__":
    sys.exit(main())
