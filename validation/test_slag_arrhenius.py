"""Offline regression checks for experimental viscosity series."""
import csv
import io
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/slag-arrhenius/scripts"))
import arrhenius


def analyze(rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["paper", "sample", "composition_mol_pct", "pressure_GPa", "T_K", "eta_Pa_s", "branch"])
    writer.writerows(rows)
    buf.seek(0)
    return arrhenius.analyze(buf)


class ArrheniusTests(unittest.TestCase):
    def test_series_keys_and_short_series(self):
        comp = '{"SiO2":50, "CaO":50}'
        rows = [
            ["a", "s", comp, "", 1000, 10, ""],
            ["a", "s", '{"CaO":50.0,"SiO2":50}', "", 2000, 1, ""],
            ["a", "s", comp, "0", 1000, 10, ""],
            ["a", "s", comp, "", 1000, 10, "cooling"],
            ["b", "s", comp, "", 1000, 10, ""],
            ["a", "s", '{"SiO2":51, "CaO":49}', "", 1000, 10, ""],
        ]
        result = analyze(rows)
        self.assertEqual([v["status"] for v in result], ["secant"] + ["single"] * 4)
        self.assertAlmostEqual(result[0]["E_kJ_mol"], 38.28951536, places=6)
        self.assertIsNone(result[0]["SE_kJ_mol"])
        self.assertIsNone(result[1]["E_kJ_mol"])

    def test_known_energy_and_cold_outlier(self):
        rows = [["a", "s", '{"X":100}', "", t, math.exp(-11 + 135000 / (8.31446261815324 * t)), ""]
                for t in [1400, 1550, 1500, 1700]]
        fit, = analyze(rows)
        self.assertAlmostEqual(fit["E_kJ_mol"], 135)
        self.assertAlmostEqual(fit["RMSE_dex"], 0)
        rows[0][5] *= 2
        shifted, = analyze(rows)
        self.assertGreater(shifted["E_kJ_mol"], 135)
        self.assertAlmostEqual(shifted["E_omit_cold"], 135)
        self.assertGreater(shifted["SE_kJ_mol"], 0)

    def test_repeated_t_nonphysical_values_and_ambiguous_basis(self):
        row = ["a", "s", '{"X":100}', "", 1300, 1, ""]
        with self.assertRaisesRegex(ValueError, "repeated"):
            analyze([row, row])
        for k, value in [(2, '{"X":1}'), (2, '{"X":50,"X":50}'), (3, 'nan'), (4, 0), (5, -1), (5, 'inf')]:
            bad = row[:]
            bad[k] = value
            with self.assertRaises(ValueError):
                analyze([bad])

    def test_flat(self):
        result = arrhenius.fit([(1000, 0), (1100, 0), (1200, 0)])
        self.assertEqual(result["status"], "flat")
        self.assertIsNone(result["SE_kJ_mol"])
