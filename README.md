# Deletable primes in base 2: extending OEIS A096235

The next two terms of the count of n-bit base-2 deletable primes, computed and
independently verified on a single workstation GPU.

This relates to OEIS [A096235](https://oeis.org/A096235), "Number of n-bit
base-2 deletable primes," which was previously known through a(38).

## Result

```
a(39) = 2,870,837,690
a(40) = 5,641,906,707
```

Write a prime in base 2. It is a deletable prime if you can remove its binary
digits one at a time, never creating a leading zero, so that every intermediate
number is also prime, down to the 2-bit base cases 2 (binary 10) and 3 (binary
11). A096235 counts how many deletable primes have exactly n bits. Computing
a(39) examined 10,285,641,778 primes of 39 bits; a(40) examined 20,051,180,846
primes of 40 bits.

## How it works

Each n-bit deletable prime is an n-bit prime from which deleting one binary
digit (with no resulting leading zero) gives an (n-1)-bit deletable prime. So
the (n-1)-bit deletable primes are all the information needed to decide the
n-bit ones, and we hold them as a dense bit vector: one bit per odd (n-1)-bit
number, set if that number is a deletable prime.

To build level n: enumerate the n-bit primes with primesieve, and on the GPU,
for each prime, delete each binary digit in turn and test whether the result is
present in the level n-1 bit vector. The primes that hit are the n-bit deletable
primes; their count is a(n), and their bits become the level n bit vector.

The bit vectors double each term: level 38 is 8 GiB, level 39 is 16 GiB. To stay
within a 16 GB GPU, large levels are processed in tiles backed by a file on
disk. Counting a(40) reads the 16 GiB level-39 predecessor in two halves and
makes two passes over the 40-bit primes, marking a per-prime found flag that is
OR-ed across the passes. Peak GPU memory stays near 8 GB.

## Reproduce

Requirements: Python 3, numpy, cupy (CUDA), sympy, and primesieve. Build
primesieve from source (github.com/kimwalisch/primesieve) and place
`primesieve.dll` in `scripts/libs/`. The larger runs assume a CUDA GPU with
several gigabytes of free memory (the runs here used an NVIDIA RTX 5080 with 16
GB). Set the `DELETABLE_WORK` environment variable to a drive with room for the
scratch bit vectors (level 39 is 16 GB on disk); it defaults to a `work/` folder
in the project.

Run everything from the repository root.

Reproduce all 38 published terms and compute a(39):

```
python scripts/run_a39.py
```

Re-verify a(39) by an independent path (level 38 tiled to disk, a different
counting kernel and chunk size):

```
python scripts/verify_a39.py
```

Build level 39 and count a(40), then re-count it with a different tiling:

```
python scripts/build_a40.py
python scripts/verify_a40.py
```

Small levels can be checked directly with the proof-of-concept, which computes
the count two unrelated ways (forward construction and backward filter) and
against the published values:

```
python scripts/poc_deletable.py
```

## Verification

These are counts, so the failure mode that matters is a silent miscount. The
guards:

- 136 unit tests, including the deletion-and-membership arithmetic checked
  exhaustively for all primes up to 16 bits and sampled to 40 bits, with each
  GPU kernel pinned bit-for-bit to a simpler reference. Run them with
  `python -m pytest tests/ -v`.
- All 38 published terms a(1) through a(38) reproduced from scratch as a hard
  gate; the production runs abort if any known term fails to reproduce.
- a(39) computed by two runs that differ in memory layout, counting kernel, and
  chunk size, both returning 2,870,837,690, plus a popcount cross-check that the
  level-38 bit vector holds exactly a(38) set bits.
- a(40) verified by building level 39 (which reproduces a(39) through both its
  build counter and an independent popcount) and then re-counting a(40) with a
  different tiling and chunk size, both returning 5,641,906,707.
- Growth ratio: a(39)/a(38) = 1.9639 and a(40)/a(39) = 1.9652, on the sequence's
  slow trend toward 2.

Full details and the run records are in `report/`.

## Layout

```
scripts/   the method, GPU kernels, the production and verification runs
tests/     unit and audit tests
report/    findings summary, the b-file (a(1)..a(40)), and run records
```

## Author

Daniel Okwor, Orygn LLC, Houston TX. Contact: daniel@orygn.tech.

Implementation tools include primesieve, CUDA, Python with NumPy and CuPy, and
AI-assisted code development. The author is responsible for all results.

## License

MIT. See LICENSE.
