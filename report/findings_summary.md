# Two new terms for OEIS A096235: a(39) and a(40)

Daniel Okwor, Orygn LLC (Houston, TX). Contact: daniel@orygn.tech.
Computation completed 2026-06-09.

## Result in one line

We computed and independently verified the next two terms of OEIS A096235, the
number of n-bit base-2 deletable primes:

    a(39) = 2,870,837,690
    a(40) = 5,641,906,707

extending the sequence, previously known through a(38), by two terms.

## Background

Write a prime in base 2. It is a deletable prime if you can remove its binary
digits one at a time, never creating a leading zero, so that every intermediate
number is also prime, down to a single-digit base case. The base-2 convention
used by A096235 takes the 2-bit primes 2 (binary 10) and 3 (binary 11) as the
base cases.

A096235 records a(n) = the number of n-bit deletable primes (those with exactly
n binary digits). It begins a(1) = 0, a(2) = 2, a(3) = 2, and was known through
a(38) = 1,461,801,309 (sequence by Michael Kleber, 2003; reference Python
program by Michael Branicky, 2022). This is a deterministic count: a(39) and
a(40) are definite integers, and the task is to compute them correctly.

## Method

Each n-bit deletable prime is an n-bit prime from which deleting some single bit
(with no resulting leading zero) yields an (n-1)-bit deletable prime. So the
(n-1)-bit deletable primes are exactly the information needed to decide the
n-bit ones. We hold that information as a dense bit vector: one bit per odd
(n-1)-bit number, set if that number is a deletable prime. The bit vector for
level n-1 has 2^(n-2) bits.

To build level n:

- Enumerate the n-bit primes with primesieve 7.5 (a segmented sieve of
  Eratosthenes).
- For each prime, on an NVIDIA RTX 5080 Laptop GPU, delete each binary digit in
  turn and test whether the result is present in the level n-1 bit vector. If
  any deletion lands on a set bit, the prime is an n-bit deletable prime.
- Count those primes (that count is a(n)), and set their bits in the level n bit
  vector so it can serve as the predecessor for level n+1.

The bit vectors grow by one bit of address per term: level 38 is 8 GiB, level 39
is 16 GiB, level 40 would be 32 GiB. To stay within the 16 GB GPU, large levels
are processed in tiles. Level 39's 16 GiB bit vector is built in slabs written to
a memory-mapped file on disk, then read back into GPU memory one word-range tile
at a time. Counting a(40) reads that 16 GiB predecessor in two halves and makes
two passes over the 40-bit primes, marking a per-prime found flag that is OR-ed
across the passes; the number of flagged primes is a(40). Peak GPU memory stays
near 8 GiB throughout.

Scale of the two new counts:

- a(39): 10,285,641,778 primes of 39 bits examined.
- a(40): 20,051,180,846 primes of 40 bits examined.

## Verification

These are counts, so the failure mode that matters is a silent miscount. The
result is guarded by independent checks at every layer.

1. Unit tests (136), covering the deletion-and-membership arithmetic (exhaustive
   for all primes up to 16 bits, sampled up to 40 bits), the bit-vector packing,
   the GPU build kernel, the streaming driver (including chunk-size independence
   and checkpoint/resume), the tiled-to-disk build, and the split-predecessor
   count. Each GPU kernel is pinned bit-for-bit to a simpler reference
   implementation.

2. The reproduction of all 38 published terms a(1) through a(38) from scratch,
   as a hard gate: the production runs abort and report nothing if any known
   term fails to reproduce. Both production runs passed this gate.

3. a(39) computed by two independent runs that differ in memory layout, counting
   kernel, and streaming granularity: one built level 38's output whole in GPU
   memory and counted with a GPU atomic add at chunk size 2^28; the other built
   level 38 in tiles written to disk and counted with a separate per-prime flag
   kernel summed on the host, at chunk size 2^26. Both returned 2,870,837,690.
   As a further check, the level-38 bit vector was found to contain exactly
   a(38) = 1,461,801,309 set bits, counted directly from the bits, independent
   of any running counter.

4. The split-predecessor counting path, which a(40) depends on, was gated on a
   known answer before use: recomputing a(39) by reading level 38 from disk in
   two halves and OR-ing flags across two passes returned 2,870,837,690.

5. a(40) verified two independent ways. Building the level-39 bit vector
   reproduced a(39) both through its build counter and through an independent
   popcount of the stored bit vector. Then a(40) itself was re-counted with a
   different tiling (four tiles instead of two, hence four passes and different
   split boundaries) and a different chunk size; both counts returned
   5,641,906,707.

6. Growth-ratio sanity. The ratio a(n)/a(n-1) rises slowly toward 2:
   a(38)/a(37) = 1.9634, a(39)/a(38) = 1.9639, a(40)/a(39) = 1.9652. The new
   terms sit on this trend.

Method independence is anchored by item 2 (the 38 published terms were computed
by others using a different, brute-force method) and by a proof-of-concept that
computes low terms two unrelated ways, by forward construction (inserting a bit
into each (n-1)-bit deletable prime) and by the backward filter used in
production; the two agree, term for term and set for set, on every level tested.

## Reproducibility

All code, tests, and verification records are released publicly (see the project
repository). The full b-file for a(1) through a(40) is included. A small level
can be reproduced directly: enumerate the n-bit primes, and for each, check
whether deleting some bit (no leading zero) gives a number in the (n-1)-bit
deletable-prime set, with {2, 3} as the 2-bit base. The GPU pipeline performs
this far faster than a scalar program, which is why the GPU was needed to reach
the 10- and 20-billion-prime scale of a(39) and a(40).

## Honest limitations

- This is a count, not a structural discovery. The contribution is the next two
  values of a known sequence.
- Terms below a(39) rest on the published sequence, reproduced here only as a
  correctness gate. The new contribution is a(39) and a(40).
- a(41) and beyond are reachable by the same method (the predecessor would be
  tiered across GPU memory, RAM, and disk), but were not computed in this work.

## Tools

primesieve 7.5 (prime generation), custom CUDA kernels (bit-vector membership,
counting), Python with NumPy and CuPy, and AI-assisted code development. The
author is responsible for all results; every claim is backed by the verification
records and tests in the repository.
