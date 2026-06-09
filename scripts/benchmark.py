"""Baseline benchmark: time each level and project the full build cost.

Builds levels 4..target with per-level timing, splitting prime-generation time
from GPU time so we can see the bottleneck before optimizing. No multi-hour run;
target defaults to a moderate level.

    python scripts/benchmark.py 33
"""
import os
import sys
import time

import cupy as cp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.deletable_driver import primesieve_source, level3_bitvector_gpu
from scripts.deletable_gpu import launch_build
from scripts.poc_deletable import KNOWN


def timed_level(n, d_prev, chunk_size, write_out):
    """Build one level, timing prime generation and GPU work separately."""
    out_nwords = ((1 << (n - 2)) + 31) // 32
    d_out = cp.zeros(out_nwords if write_out else 1, dtype=cp.uint32)
    d_count = cp.zeros(1, dtype=cp.uint64)
    gpu_time = 0.0
    n_primes = 0
    t_total0 = time.perf_counter()
    for primes in primesieve_source(n, chunk_size):
        t0 = time.perf_counter()
        d_primes = cp.asarray(primes, dtype=cp.uint64)
        launch_build(d_primes, n, d_prev, d_out, d_count, write_out)
        cp.cuda.Stream.null.synchronize()
        gpu_time += time.perf_counter() - t0
        n_primes += len(primes)
        del d_primes
    total_time = time.perf_counter() - t_total0
    gen_time = total_time - gpu_time  # primesieve generation (the remainder)
    count = int(d_count.get()[0])
    return count, gen_time, gpu_time, n_primes, (d_out if write_out else None)


def main():
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 33
    chunk_size = 1 << 30
    d_prev = level3_bitvector_gpu()
    print(f"{'lvl':>3} {'a(n)':>14} {'primes':>13} {'gen(s)':>8} {'gpu(s)':>8} {'tot(s)':>8} {'ok':>3}")
    total = 0.0
    for n in range(4, target + 1):
        write_out = (n < target)
        count, gen_t, gpu_t, npr, d_out = timed_level(n, d_prev, chunk_size, write_out)
        tot = gen_t + gpu_t
        total += tot
        ok = "OK" if (n <= 38 and count == KNOWN[n - 1]) else "?"
        print(f"{n:>3} {count:>14} {npr:>13} {gen_t:>8.2f} {gpu_t:>8.2f} {tot:>8.2f} {ok:>3}")
        sys.stdout.flush()
        if write_out:
            del d_prev
            d_prev = d_out
    print(f"\nCumulative time to level {target}: {total:.1f}s")


if __name__ == "__main__":
    main()
