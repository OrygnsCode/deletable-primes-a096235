"""Independent re-verification of A096235 a(39) by different run parameters.

The original run (run_a39.py) built every level with the production build kernel
(GPU atomicAdd counting), chunk size 1<<28. If a(39) were an artifact of that
streaming granularity, a transient GPU fault, or atomicAdd ordering, a re-run
with the same parameters could repeat it. So this run deliberately differs on
the axes that would expose such a fault:

  - a different chunk size (1<<26 vs 1<<28): different chunk boundaries, far more
    kernel launches, different streaming order;
  - a(39) counted with a *different kernel* than the original: the per-prime
    `flags` kernel summed on the host, instead of the build kernel's GPU
    atomicAdd. The two kernels share no counting code.

Levels 4..38 are rebuilt as the gate (must reproduce every published term), then
a(39) is recounted and checked against the recorded value. The deletion and
membership arithmetic is the same (it is exhaustively unit-tested and confirmed
against an independent engine separately); what this run rules out is a
streaming, ordering, or environmental fluke in the original.

    python scripts/verify_a39.py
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
    DeletableBuilder, build_level_tiled_host, level3_bitvector_gpu,
    primesieve_source,
)
from scripts.deletable_gpu import gpu_deletable_flags
from scripts.poc_deletable import KNOWN

TARGET = 39
TILE_LEVEL = 38                  # level 38's 8 GiB output is tiled to disk
N_TILES = 2                      # two 4 GiB tiles
CHUNK_SIZE = 1 << 26             # deliberately different from run_a39 (1 << 28)
RECORDED_A39 = 2870837690        # from logs/run_a39_20260608T062245Z.json
VRAM_REQUIRED = 9 * (1 << 30)    # tiled-to-disk path peaks ~8 GiB
UPLOAD_PIECE = 1 << 26           # words (256 MB) per disk->VRAM copy at level 39


def pick_work_dir():
    """Directory for the ~8 GB level-38 scratch memmap. Override with the
    DELETABLE_WORK environment variable to point at a roomy drive; defaults to
    a 'work' folder next to the project."""
    work = os.environ.get("DELETABLE_WORK") or os.path.join(PROJECT_ROOT, "work")
    os.makedirs(work, exist_ok=True)
    return work


def preflight():
    free, total = cp.cuda.runtime.memGetInfo()
    print(f"VRAM free {free / (1 << 30):.1f} GiB / total {total / (1 << 30):.1f} GiB")
    if free < VRAM_REQUIRED:
        print(f"NOT ENOUGH VRAM: tiled-to-disk path peaks ~8 GiB, only "
              f"{free / (1 << 30):.1f} GiB free.")
        return False
    return True


def main():
    if not preflight():
        return 1

    builder = DeletableBuilder(source=primesieve_source, chunk_size=CHUNK_SIZE)
    counts = {1: 0, 2: 2, 3: 2}
    per_level = []
    d_prev = level3_bitvector_gpu()

    print(f"{'lvl':>3} {'a(n)':>14} {'time(s)':>8} status")
    run_t0 = time.perf_counter()

    # Levels 4..37: production build kernel at chunk size 1<<26 (output fits
    # VRAM with room to spare; peak here is ~6 GiB at level 37).
    for n in range(4, TILE_LEVEL):
        t0 = time.perf_counter()
        count, d_out = builder.build_one_level(n, d_prev, write_out=True)
        dt = time.perf_counter() - t0
        counts[n] = count
        if count != KNOWN[n - 1]:
            print(f"{n:>3} {count:>14} {dt:>8.1f} GATE FAILED (published {KNOWN[n-1]})")
            print("\nABORTED: a known term did not reproduce.")
            return 2
        print(f"{n:>3} {count:>14} {dt:>8.1f} gate OK")
        sys.stdout.flush()
        per_level.append({"n": n, "a_n": count, "time_s": round(dt, 2)})
        del d_prev
        d_prev = d_out

    # Level 38: build the 8 GiB output in two tiles, parked in a memmap on the
    # roomiest drive. Peak VRAM stays ~8 GiB (predecessor + one tile).
    work_dir = pick_work_dir()
    out_nwords = ((1 << (TILE_LEVEL - 2)) + 31) // 32
    mmap_path = os.path.join(work_dir, "level38_verify.bin")
    mm = np.memmap(mmap_path, dtype=np.uint32, mode="w+", shape=(out_nwords,))
    print(f"  (level 38 tiled to {mmap_path}, {out_nwords * 4 / (1<<30):.0f} GiB)")
    sys.stdout.flush()

    t0 = time.perf_counter()
    count38, _ = build_level_tiled_host(TILE_LEVEL, d_prev, N_TILES, CHUNK_SIZE,
                                        write_out=True, host_out=mm)
    dt = time.perf_counter() - t0
    counts[38] = count38
    if count38 != KNOWN[37]:
        print(f"{38:>3} {count38:>14} {dt:>8.1f} GATE FAILED (published {KNOWN[37]})")
        print("\nABORTED: a(38) did not reproduce.")
        return 2
    print(f"{38:>3} {count38:>14} {dt:>8.1f} gate OK (tiled x{N_TILES} -> disk)")
    sys.stdout.flush()
    per_level.append({"n": 38, "a_n": count38, "time_s": round(dt, 2),
                      "tiled_to_disk": N_TILES})

    # Free the level-37 predecessor, then stream the level-38 bit vector from
    # disk into VRAM in pieces (no large contiguous host buffer).
    del d_prev
    cp.get_default_memory_pool().free_all_blocks()
    d_bv38 = cp.empty(out_nwords, dtype=cp.uint32)
    for a in range(0, out_nwords, UPLOAD_PIECE):
        b = min(a + UPLOAD_PIECE, out_nwords)
        d_bv38[a:b] = cp.asarray(np.ascontiguousarray(mm[a:b]))
    del mm

    # Level 39: count a(39) with the flags kernel (host-summed), a different
    # counting path than the build kernel's GPU atomicAdd used by run_a39.
    t0 = time.perf_counter()
    count39 = 0
    for primes in primesieve_source(39, CHUNK_SIZE):
        # gpu_deletable_flags takes a host array and uploads internally; d_bv38
        # is already on the GPU so it is used in place.
        flags = gpu_deletable_flags(primes, 39, d_bv38)
        count39 += int(flags.sum())
    dt = time.perf_counter() - t0
    counts[39] = count39
    per_level.append({"n": 39, "a_n": count39, "time_s": round(dt, 2),
                      "counted_by": "flags_kernel_host_sum"})
    print(f"{39:>3} {count39:>14} {dt:>8.1f} NEW TERM (flags-counted)")

    # Clean up the scratch file.
    try:
        os.remove(mmap_path)
    except OSError:
        pass

    total_t = time.perf_counter() - run_t0
    all_known = all(counts[n] == KNOWN[n - 1] for n in range(2, 39))
    match = (count39 == RECORDED_A39)
    verdict = all_known and match

    print()
    print(f"all known terms reproduced : {all_known}")
    print(f"a(39) this run             : {count39}")
    print(f"a(39) recorded (run_a39)   : {RECORDED_A39}")
    print(f"MATCH                      : {match}")
    print(f"total time                 : {total_t:.1f}s")
    print(f"\nVERIFICATION {'PASSED' if verdict else 'FAILED'}")

    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    props = cp.cuda.runtime.getDeviceProperties(0)
    result = {
        "sequence": "A096235",
        "purpose": "independent re-verification of a(39): different chunk size, "
                   "level 38 tiled to disk, and a different counting kernel",
        "a39_this_run": count39,
        "a39_recorded": RECORDED_A39,
        "match": match,
        "all_known_reproduced": all_known,
        "verdict": "PASSED" if verdict else "FAILED",
        "a39_counted_by": "flags_kernel_host_sum",
        "level38_tiled_to_disk": N_TILES,
        "chunk_size": CHUNK_SIZE,
        "counts": {str(k): v for k, v in counts.items()},
        "per_level": per_level,
        "total_time_s": round(total_t, 1),
        "gpu": props["name"].decode(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = os.path.join(log_dir, f"verify_a39_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results: {out_path}")
    return 0 if verdict else 3


if __name__ == "__main__":
    sys.exit(main())
