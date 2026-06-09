"""End-to-end audit of the streaming driver.

The driver is the orchestration that the multi-hour run will use: chunked prime
streaming, GPU accumulation, level chaining, checkpoint/resume. It must:

1. Reproduce the published terms through the full streaming path.
2. Give identical results regardless of chunk size (streaming correctness).
3. Survive checkpoint and resume with no change to the result.
4. Agree across both prime sources (primesieve and sympy).

Run from the project root (06_deletable_primes):
    python -m pytest tests/test_driver.py -v
"""
import os
import sys

import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.poc_deletable import KNOWN

try:
    import cupy  # noqa: F401
    from scripts.deletable_driver import DeletableBuilder, sympy_source, primesieve_source
    GPU = True
except (ImportError, OSError):
    GPU = False

pytestmark = pytest.mark.skipif(not GPU, reason="cupy / primesieve not available")


class TestDriverReproduces:
    def test_to_26_primesieve(self):
        b = DeletableBuilder(source=primesieve_source, chunk_size=1 << 24)
        counts = b.build_to(26)
        for n in range(2, 27):
            assert counts[n] == KNOWN[n - 1], (
                f"a({n}): driver {counts[n]} vs published {KNOWN[n - 1]}"
            )


class TestChunkSizeIndependence:
    def test_various_chunk_sizes_agree(self):
        results = []
        for cs in [1 << 20, 1 << 23, 1 << 26]:
            b = DeletableBuilder(source=primesieve_source, chunk_size=cs)
            results.append(b.build_to(24))
        for r in results[1:]:
            assert r == results[0], "chunk size changed the result"
        for n in range(2, 25):
            assert results[0][n] == KNOWN[n - 1]


class TestCheckpointResume:
    def test_resume_matches_uninterrupted(self, tmp_path):
        state_dir = str(tmp_path / "state")

        # Build to level 16, checkpointed, then stop.
        b1 = DeletableBuilder(source=primesieve_source, chunk_size=1 << 22,
                              state_dir=state_dir)
        c1 = b1.build_to(16)
        for n in range(2, 17):
            assert c1[n] == KNOWN[n - 1]

        # Resume and carry on to level 26.
        b2 = DeletableBuilder(source=primesieve_source, chunk_size=1 << 22,
                              state_dir=state_dir)
        c2 = b2.build_to(26, resume=True)
        for n in range(2, 27):
            assert c2[n] == KNOWN[n - 1], f"resumed a({n}) wrong"

    def test_checkpoint_files_roll(self, tmp_path):
        state_dir = str(tmp_path / "roll")
        b = DeletableBuilder(source=primesieve_source, chunk_size=1 << 22,
                             state_dir=state_dir)
        b.build_to(20)
        # Rolling window keeps at most the latest couple of level bit vectors,
        # not all of them.
        npys = [f for f in os.listdir(state_dir) if f.endswith(".npy")]
        assert len(npys) <= 2, f"expected rolling window, found {npys}"
        assert os.path.exists(os.path.join(state_dir, "counts.json"))


class TestPrimeSourcesAgree:
    def test_sympy_vs_primesieve(self):
        a = DeletableBuilder(source=sympy_source, chunk_size=1 << 18).build_to(18)
        b = DeletableBuilder(source=primesieve_source, chunk_size=1 << 18).build_to(18)
        assert a == b
        for n in range(2, 19):
            assert a[n] == KNOWN[n - 1]
