"""Numerical and command-line checks for the static crystal EOS skill."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "skills/crystal-eos/scripts/fit_eos.py"
SPEC = importlib.util.spec_from_file_location("fit_eos", SCRIPT)
eos = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eos)


class CrystalEosTests(unittest.TestCase):
    def test_quadratic_limit_of_bm3(self):
        for radius in (2, 3):
            v = np.arange(16 - radius, 17 + radius, dtype=float)
            energy = -4 + 10 * ((16 / v)**(2/3) - 1)**2
            fit = eos.fit_bm3(v, energy)
            self.assertAlmostEqual(fit["V0_A3_atom"], 16)
            self.assertAlmostEqual(fit["Bprime"], 4)
            self.assertAlmostEqual(fit["B0_GPa"], 89.009813)

    def setUp(self):
        self.v = np.linspace(14.5, 17.7, 11)
        ratio = (16 / self.v) ** (1 / 3)
        x = ratio**2 - 1
        bulk = 80 / 160.2176634
        self.energy = -3.1 + 9 * 16 * bulk / 16 * (2 * x**2 + 1.3 * x**3)
        self.pressure = 1.5 * 80 * (ratio**7 - ratio**5) * (1 + 0.75 * 1.3 * x)

    def test_bm3_translation_and_derivatives(self):
        result = eos.fit_bm3(self.v, self.energy + 12.5, self.pressure)
        self.assertAlmostEqual(result["B0_GPa"], 80)
        self.assertAlmostEqual(result["Bprime"], 5.3)
        self.assertAlmostEqual(result["E0_eV_atom"], 9.4)
        self.assertAlmostEqual(result["V0_A3_atom"], 16)
        self.assertNotIn("a0_A", result)
        self.assertLess(result["rmse_meV_atom"], 1e-8)
        np.testing.assert_allclose(result["pressure_residuals_GPa"], 0, atol=1e-8)

    def test_cli_cell_basis_reversed_rows_pressure_bar_and_narrow_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            table = Path(directory) / "scan.dat"
            np.savetxt(table, np.column_stack([4 * self.energy, self.pressure * 10000, 4 * self.v])[::-1])
            run = subprocess.run([sys.executable, str(SCRIPT), str(table), "--volume", "3",
                                  "--energy", "1", "--basis-atoms", "4", "--cubic-atoms", "4",
                                  "--pressure", "2", "--pressure-unit", "bar", "--trim", "2"],
                                 capture_output=True, text=True, check=True)
        results = json.loads(run.stdout)
        for name, n in (("full", 11), ("trimmed", 7)):
            result = results[name]
            self.assertEqual(result["points"], n)
            self.assertAlmostEqual(result["E0_eV_atom"], -3.1)
            self.assertAlmostEqual(result["a0_A"], 4)
            self.assertAlmostEqual(result["B0_GPa"], 80)
            np.testing.assert_allclose(result["pressure_residuals_GPa"], 0, atol=1e-8)

    def test_reject_incomplete_or_nonphysical_scans(self):
        for v, e in ((self.v[:4], self.energy[:4]), (self.v, self.v),
                     (self.v, -self.v), (self.v, self.energy * np.nan),
                     (self.v.round(), self.energy), (-self.v, self.energy)):
            with self.subTest(v=v, e=e), self.assertRaises(ValueError):
                eos.fit_bm3(v, e)
        with self.assertRaises(ValueError):
            eos.fit_bm3(self.v, self.energy, self.pressure[:-1])


if __name__ == "__main__":
    unittest.main()
