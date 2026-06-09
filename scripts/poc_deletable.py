"""Proof-of-concept: verify my understanding of A096235 before any real build.

Implements TWO independent methods to compute the number of n-bit base-2
deletable primes, and checks that:
  (1) my forward-construction method agrees with
  (2) the reference backward-filter method (Michael Branicky's approach), and
  (3) both agree with the published A096235 values.

If all three agree across every level we test, my understanding of the
definition and the construction is correct and we can build the fast version.

Uses sympy.isprime (slow but unimpeachably correct) so this is a correctness
proof, not a speed test. We only go as high as is fast with sympy.
"""
from sympy import isprime

# Published A096235 values, a(1)..a(38), offset 1.
KNOWN = [0, 2, 2, 2, 3, 6, 6, 11, 18, 31, 49, 87, 155, 253, 427, 781, 1473,
         2703, 5094, 9592, 18376, 35100, 67183, 129119, 249489, 482224,
         930633, 1803598, 3502353, 6813094, 13271996, 25892906, 50583039,
         98948426, 193629933, 379398057, 744508765, 1461801309]


def backward_levels(max_n):
    """Reference method: test every n-bit number. Returns dict n -> set, and counts."""
    counts = {1: 0}
    s = {2, 3}  # 2-bit deletable primes
    counts[2] = len(s)
    levels = {2: set(s)}
    for n in range(3, max_n + 1):
        snxt = set()
        for i in range(2 ** (n - 1), 2 ** n):
            if not isprime(i):
                continue
            b = bin(i)[2:]
            for j in range(len(b)):
                t = b[:j] + b[j + 1:]
                if t and t[0] != '0' and int(t, 2) in s:
                    snxt.add(i)
                    break
        levels[n] = snxt
        counts[n] = len(snxt)
        s = snxt
    return counts, levels


def forward_levels(max_n):
    """My method: build level n by inserting a bit into each element of level n-1."""
    counts = {1: 0}
    s = {2, 3}  # 2-bit deletable primes
    counts[2] = len(s)
    levels = {2: set(s)}
    for n in range(3, max_n + 1):
        snxt = set()
        for q in s:
            b = bin(q)[2:]  # (n-1)-bit string, leading '1'
            # insert a bit at each position 0..n-1 (len becomes n)
            for pos in range(n):
                for bit in ('0', '1'):
                    cand = b[:pos] + bit + b[pos:]
                    if cand[0] == '0':
                        continue  # no leading zero -> not an n-bit number
                    if len(cand) != n:
                        continue
                    val = int(cand, 2)
                    if val in snxt:
                        continue
                    if isprime(val):
                        snxt.add(val)
        levels[n] = snxt
        counts[n] = len(snxt)
        s = snxt
    return counts, levels


def main():
    MAX_N = 22  # high enough to be convincing, low enough to be fast with sympy
    print(f"Verifying A096235 up to n={MAX_N} with forward and backward methods.\n")

    bc, blevels = backward_levels(MAX_N)
    fc, flevels = forward_levels(MAX_N)

    print(f"{'n':>3} {'known':>10} {'backward':>10} {'forward':>10} {'sets_eq':>8} {'verdict':>8}")
    all_ok = True
    for n in range(1, MAX_N + 1):
        known = KNOWN[n - 1]
        bn = bc.get(n)
        fn = fc.get(n)
        sets_eq = (blevels.get(n, set()) == flevels.get(n, set())) if n >= 2 else True
        ok = (known == bn == fn) and sets_eq
        all_ok = all_ok and ok
        print(f"{n:>3} {known:>10} {bn!s:>10} {fn!s:>10} {str(sets_eq):>8} "
              f"{'OK' if ok else 'FAIL':>8}")

    print()
    print("ALL CHECKS PASS" if all_ok else "*** MISMATCH DETECTED ***")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
