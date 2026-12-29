"""Check FFT results against direct sums and all balanced four-atom colorings."""
import itertools
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/local-composition-memory/scripts"))
from memory import curves


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.species = np.array([0, 0, 1, 1])
        self.steps = [10, 12, 14]
        self.edges = [[0, 0, 1], [0, 0, 2], [0, 1, 3],
                      [1, 0, 3], [1, 1, 0], [1, 1, 2],
                      [2, 0, 1], [2, 0, 2], [2, 1, 0]]

    def test_direct_and_all_colorings(self):
        r = curves(self.species, self.steps, self.edges[::-1], 0, 2, 0.05)
        adj = np.zeros((3, 2, 4))
        for t, i, j in self.edges:
            adj[t, i, j] = 1
        weights = adj / adj.sum(axis=2, keepdims=True)
        mean = (weights @ self.species).mean(axis=1)
        w = weights * (self.species - mean[:, None, None])
        q = w.sum(axis=2)
        cov = np.zeros(3)
        for pair in itertools.combinations(range(4), 2):
            values = weights[:, :, pair].sum(axis=2)
            values -= values.mean(axis=1, keepdims=True)
            for lag in range(3):
                cov[lag] += (values[:3-lag] * values[lag:]).mean()
        np.testing.assert_allclose(r["C_mark"], cov / cov[0], atol=1e-13)
        for lag in range(3):
            same = (w[:3-lag] * w[lag:]).sum(axis=2).mean()
            total = (q[:3-lag] * q[lag:]).mean()
            self.assertAlmostEqual(r["same"][lag], same)
            self.assertAlmostEqual(r["total"][lag], total)
            self.assertAlmostEqual(r["distinct"][lag], total - same)
        np.testing.assert_allclose(r["time_ps"], [0, .1, .2])
        self.assertEqual(r["origins"], [3, 2, 1])

    def test_return_is_allowed(self):
        edges = [[0,0,2], [0,1,0], [1,0,1], [1,1,3], [2,0,2], [2,1,0]]
        r = curves(self.species, self.steps, edges, 0, 2, 0.05)
        np.testing.assert_allclose(r["C"], [1, -1, 1])
        self.assertAlmostEqual(r["same"][2], r["total"][0])
        self.assertAlmostEqual(r["same"][1], 0)

    def test_reject_invalid(self):
        for bad in [self.edges + [self.edges[0]], self.edges[:-1], self.edges + [[0,0,0]],
                    self.edges + [[0,0,4]], [[t, i, 2] for t in range(3) for i in range(2)]]:
            with self.assertRaises(ValueError):
                curves(self.species, self.steps, bad, 0, 2, 0.05)
        with self.assertRaisesRegex(ValueError, "equally spaced"):
            curves(self.species, [10, 14, 16], self.edges, 0, 2, 0.05)
