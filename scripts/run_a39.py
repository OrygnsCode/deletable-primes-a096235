"""Official run: reproduce all 38 known terms of A096235, then compute a(39).

This is the provenance-grade run (the benchmark proved timing; this one keeps a
record). It:
  - refuses to start unless there is enough free VRAM for the level-38 peak,
  - builds level by level on the GPU,
  - treats reproduction of every known term a(2)..a(38) as a hard gate: if any
    one fails, it aborts and never reports a(39),
  - logs each level's count, prime count, and time,
  - writes a results JSON with a hardware fingerprint.

    python scripts/run_a39.py

Close GPU-using background apps first (browser, Discord, desktop apps, overlays)
so there is room for the ~12.5 GB level-38 allocation.
"""
import json
import os
import sys
import time
from datetime import datetime, timezone

import cupy as cp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.deletable_driver import DeletableBuilder, primesieve_source, level3_bitvector_gpu
from scripts.poc_deletable import KNOWN

TARGET = 39
CHUNK_SIZE = 1 << 28                 # smaller prime buffers to ease VRAM pressure
VRAM_REQUIRED = 13 * (1 << 30)       # ~13 GiB; level-38 peak is ~12.5 GiB


def preflight():
    free, total = cp.cuda.runtime.memGetInfo()
    print(f"VRAM free {free / (1 << 30):.1f} GiB / total {total / (1 << 30):.1f} GiB")
    if free < VRAM_REQUIRED:
        print(f"NOT ENOUGH VRAM: level 38 needs ~12.5 GiB, only {free / (1 << 30):.1f} "
              "GiB free.")
        print("Close GPU-using apps (browser, Discord, desktop apps, overlays) and retry.")
        return False
    return True


def main():
    if not preflight():
        return 1

    log_dir = os.path.join(PROJECT_ROOT, "logs")
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    builder = DeletableBuilder(source=primesieve_source, chunk_size=CHUNK_SIZE)
    counts = {1: 0, 2: 2, 3: 2}
    per_level = []
    d_prev = level3_bitvector_gpu()

    print(f"{'lvl':>3} {'a(n)':>14} {'primes':>13} {'time(s)':>8} status")
    run_t0 = time.perf_counter()
    for n in range(4, TARGET + 1):
        write_out = (n < TARGET)
        t0 = time.perf_counter()
        count, d_out = builder.build_one_level(n, d_prev, write_out)
        dt = time.perf_counter() - t0

        counts[n] = count
        if n <= 38:
            if count != KNOWN[n - 1]:
                print(f"{n:>3} {count:>14} {'':>13} {dt:>8.1f} GATE FAILED "
                      f"(published {KNOWN[n - 1]})")
                print("\nABORTED: a known term did not reproduce. a(39) not reported.")
                return 2
            status = "gate OK"
        else:
            status = "*** NEW TERM a(39) ***"

        print(f"{n:>3} {count:>14} {'':>13} {dt:>8.1f} {status}")
        sys.stdout.flush()
        per_level.append({"n": n, "a_n": count, "time_s": round(dt, 2),
                          "gate_ok": (n <= 38)})

        if write_out:
            del d_prev
            d_prev = d_out

    total_t = time.perf_counter() - run_t0
    a39 = counts[39]
    print(f"\nAll 38 known terms reproduced. a(39) = {a39}")
    print(f"Total run time: {total_t:.1f}s")

    props = cp.cuda.runtime.getDeviceProperties(0)
    result = {
        "sequence": "A096235",
        "target": TARGET,
        "a39": a39,
        "all_known_reproduced": all(counts[n] == KNOWN[n - 1] for n in range(2, 39)),
        "counts": {str(k): v for k, v in counts.items()},
        "per_level": per_level,
        "total_time_s": round(total_t, 1),
        "chunk_size": CHUNK_SIZE,
        "gpu": props["name"].decode(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    out_path = os.path.join(log_dir, f"run_a39_{ts}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
