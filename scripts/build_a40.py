"""Compute A096235 a(40), building on the verified level-38 bit vector.

Pipeline (each stage gated):
  1. Load the level-38 bit vector (8 GiB) from disk into VRAM.
  2. Build the level-39 bit vector (16 GiB) tiled to a disk memmap, with level 38
     as predecessor. GATE: the build count must equal a(39) = 2,870,837,690, and
     (independently) the number of set bits in the stored level-39 bit vector
     must also equal a(39).
  3. Count a(40) by reading the level-39 bit vector from disk in two 8 GiB tiles
     and OR-ing a per-prime found flag across the two passes (count_level_split).
  4. Sanity: a(40)/a(39) should sit near the sequence's growth ratio (~1.96).

Level 39 is left on disk (it is the predecessor an a(41) attempt would need, and
the input to an independent re-verification of a(40)).

    python scripts/build_a40.py
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import cupy as cp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.deletable_driver import (
    build_level_tiled_host, count_level_split, disk_tile_loader, popcount_packed,
)
from scripts.sieve_primesieve import primesieve_count

A39 = 2870837690
CHUNK_SIZE = 1 << 27
L39_BUILD_TILES = 8              # 16 GiB output in 2 GiB tiles (peak VRAM ~10 GiB)
A40_COUNT_TILES = 2             # level 39 read as two 8 GiB halves to count a(40)
VRAM_REQUIRED = 12 * (1 << 30)
WORK = os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work")
L38_PATH = os.path.join(WORK, "level38_verify.bin")
L39_PATH = os.path.join(WORK, "level39.bin")


def load_l38_to_vram(path, nwords, piece=1 << 26):
    mm = np.memmap(path, dtype=np.uint32, mode="r", shape=(nwords,))
    d = cp.empty(nwords, dtype=cp.uint32)
    for a in range(0, nwords, piece):
        b = min(a + piece, nwords)
        d[a:b] = cp.asarray(np.ascontiguousarray(mm[a:b]))
    del mm
    return d


def main():
    free, total = cp.cuda.runtime.memGetInfo()
    print(f"VRAM free {free/(1<<30):.1f} GiB / total {total/(1<<30):.1f} GiB")
    if free < VRAM_REQUIRED:
        print(f"NOT ENOUGH VRAM: need ~{VRAM_REQUIRED/(1<<30):.0f} GiB free.")
        return 1
    if not os.path.exists(L38_PATH):
        print(f"level-38 file missing: {L38_PATH} (run verify_a39.py first)")
        return 1

    l38_nwords = ((1 << 36) + 31) // 32          # 2^31 words (8 GiB)
    l39_nwords = ((1 << 37) + 31) // 32          # 2^32 words (16 GiB)
    os.makedirs(WORK, exist_ok=True)
    run_t0 = time.perf_counter()

    # 1. level 38 -> VRAM
    t0 = time.perf_counter()
    d_l38 = load_l38_to_vram(L38_PATH, l38_nwords)
    print(f"loaded level 38 to VRAM (8 GiB) in {time.perf_counter()-t0:.1f}s")
    sys.stdout.flush()

    # 2. build level 39 (16 GiB) tiled to disk
    mm39 = np.memmap(L39_PATH, dtype=np.uint32, mode="w+", shape=(l39_nwords,))
    t0 = time.perf_counter()
    count39, _ = build_level_tiled_host(39, d_l38, L39_BUILD_TILES, CHUNK_SIZE,
                                        write_out=True, host_out=mm39)
    dt = time.perf_counter() - t0
    print(f"built level 39 to disk: build-count a(39)={count39}  ({dt:.1f}s)")
    if count39 != A39:
        print(f"GATE FAILED: level-39 build count {count39} != a(39) {A39}")
        return 2
    del d_l38
    cp.get_default_memory_pool().free_all_blocks()

    # independent gate: set bits in level 39 must equal a(39)
    t0 = time.perf_counter()
    pop = 0
    piece = 1 << 26
    for a in range(0, l39_nwords, piece):
        b = min(a + piece, l39_nwords)
        pop += int(np.bitwise_count(mm39[a:b]).sum(dtype=np.int64))
    print(f"level-39 set bits = {pop}  (popcount, {time.perf_counter()-t0:.1f}s)")
    if pop != A39:
        print(f"GATE FAILED: level-39 popcount {pop} != a(39) {A39}")
        return 2
    del mm39
    print("GATE OK: level 39 reproduces a(39) two independent ways.")
    sys.stdout.flush()

    # 3. count a(40) via two-pass split over level 39
    n_primes_40 = primesieve_count(1 << 39, (1 << 40) - 1)
    print(f"counting a(40): {n_primes_40} primes of 40 bits, level 39 in "
          f"{A40_COUNT_TILES} tiles")
    sys.stdout.flush()
    t0 = time.perf_counter()
    a40 = count_level_split(40, l39_nwords,
                            disk_tile_loader(L39_PATH, l39_nwords),
                            A40_COUNT_TILES, CHUNK_SIZE, n_primes_40)
    dt = time.perf_counter() - t0
    ratio = a40 / A39
    total_t = time.perf_counter() - run_t0

    print()
    print(f"a(39) = {A39}")
    print(f"a(40) = {a40}   ({dt:.1f}s)")
    print(f"a(40)/a(39) = {ratio:.4f}   (prior ratios ~1.962-1.964)")
    print(f"total time: {total_t:.1f}s")

    props = cp.cuda.runtime.getDeviceProperties(0)
    result = {
        "sequence": "A096235",
        "a39": A39,
        "a40": a40,
        "ratio_a40_a39": round(ratio, 6),
        "level39_build_count": count39,
        "level39_popcount": pop,
        "n_primes_40bit": n_primes_40,
        "l39_build_tiles": L39_BUILD_TILES,
        "a40_count_tiles": A40_COUNT_TILES,
        "chunk_size": CHUNK_SIZE,
        "total_time_s": round(total_t, 1),
        "gpu": props["name"].decode(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = os.path.join(log_dir, f"build_a40_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results: {out_path}")
    print(f"(level 39 left at {L39_PATH} for a(40) re-verification / a(41))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
