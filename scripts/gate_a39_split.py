"""Gate the split-predecessor count path on a known answer before using it on a(40).

a(40) will be counted with count_level_split, reading an oversized predecessor
(level 39, 16 GiB) from disk in tiles. Before trusting that on an unknown value,
exercise the exact same path on a value we have already verified: recompute a(39)
by reading the level-38 bit vector from disk and splitting it into halves. If
this returns 2,870,837,690, the disk-tiled split path is sound end to end.

Reuses the level-38 file written by verify_a39.py.

    python scripts/gate_a39_split.py [path_to_level38.bin]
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

N = 39
N_TILES = 2                      # level 38 (8 GiB) read as two 4 GiB halves
CHUNK_SIZE = 1 << 26
EXPECTED_A39 = 2870837690
DEFAULT_PATH = os.path.join(
    os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work"),
    "level38_verify.bin")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PATH
    pred_nwords = ((1 << (N - 3)) + 31) // 32      # level-38 words = 2^31
    expected_bytes = pred_nwords * 4
    if not os.path.exists(path):
        print(f"level-38 file not found: {path}")
        print("Run scripts/verify_a39.py to build it first.")
        return 1
    if os.path.getsize(path) != expected_bytes:
        print(f"size mismatch: {os.path.getsize(path)} vs expected {expected_bytes}")
        return 1

    n_primes = primesieve_count(1 << (N - 1), (1 << N) - 1)
    free, _ = cp.cuda.runtime.memGetInfo()
    print(f"VRAM free {free/(1<<30):.1f} GiB")
    print(f"counting a(39) via split path: level 38 from disk, {N_TILES} tiles, "
          f"{n_primes} primes of {N} bits")

    t0 = time.perf_counter()
    count = count_level_split(N, pred_nwords, disk_tile_loader(path, pred_nwords),
                              N_TILES, CHUNK_SIZE, n_primes)
    dt = time.perf_counter() - t0

    match = (count == EXPECTED_A39)
    print(f"\na(39) split path : {count}   ({dt:.1f}s)")
    print(f"a(39) expected   : {EXPECTED_A39}")
    print(f"MATCH            : {match}")
    print(f"\nSPLIT-PATH GATE {'PASSED' if match else 'FAILED'}")
    return 0 if match else 3


if __name__ == "__main__":
    sys.exit(main())
