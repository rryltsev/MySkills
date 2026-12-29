"""Check temperature matching, dimensional conversions and QHA interpolation offline."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/thermal-property-audit/scripts"
sys.path.insert(0, str(SCRIPTS))
from audit_thermal import audit


HEADER = "sample,T_K,quantity,value,unit\n"


def series(sample="A", t=900, conductivity=16):
    return [f"{sample},{t},{suffix}" for suffix in (
        "Cp,0.5,J/(g*K)", "D,4,mm2/s", f"lambda,{conductivity},W/(m*K)", "rho,8000,kg/m3")]


class ThermalAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "input.csv"
        self.qha = Path(tmp.name) / "QHA background.csv"
        self.write(series())
        self.qha.write_text(HEADER + "A,1000,Cp,460,J/(kg*K)\nA,800,Cp,420,J/(kg*K)\n",
                            encoding="utf-8")

    def write(self, rows):
        self.data.write_text(HEADER + "\n".join(rows), encoding="utf-8-sig")

    def test_example_mixed_units(self):
        row = audit(self.data, self.qha)["rows"][0]
        self.assertEqual(row["lambda_calc_W_mK"], 16)
        self.assertEqual(row["qha_status"], "interpolated")
        self.assertEqual(row["qha_bracket_K"], [800, 1000])
        self.assertAlmostEqual(row["Cp_qha_J_gK"], 0.44)
        self.assertAlmostEqual(row["Cp_residual_J_gK"], 0.06)

    def test_interleaved_samples_and_si(self):
        second = ["B,900,D,5e-6,m2/s", "B,900,rho,4,g/cm3", "B,900,Cp,600,J/(kg*K)",
                  "B,900,lambda,12,W/(m*K)"]
        self.write([r for pair in zip(second, series()) for r in pair])
        a, b = audit(self.data, self.qha)["rows"]
        self.assertEqual((a["sample"], b["sample"]), ("A", "B"))
        self.assertEqual(b["lambda_calc_W_mK"], 12)
        self.assertEqual(b["qha_status"], "no_sample")
        self.assertIsNone(b["Cp_residual_J_gK"])

    def test_endpoints_and_no_extrapolation(self):
        self.write(series(t=1000) + series(t=700) + series(t=800) + series(t=1100))
        rows = audit(self.data, self.qha)["rows"]
        self.assertEqual([r["qha_status"] for r in rows],
                         ["outside_grid", "exact", "exact", "outside_grid"])
        self.assertEqual([r["Cp_qha_J_gK"] for r in rows], [None, 0.42, 0.46, None])

    def test_bad_input_is_rejected(self):
        for rows in (series()[:-1], series() + [series()[0]],
                     series()[1:] + ["A,899.99,Cp,0.5,J/(g*K)"],
                     series()[1:] + ["A,900,Cp,30,J/(mol*K)"],
                     series()[1:] + ["A,900,Cp,nan,J/(g*K)"], series(conductivity=0)):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.write(rows)
                audit(self.data)

    def test_cli_exit_status_and_signed_error(self):
        cmd = [sys.executable, str(SCRIPTS / "audit_thermal.py"), str(self.data),
               "--qha", str(self.qha), "--rtol", "0.01"]
        self.assertEqual(json.loads(subprocess.check_output(cmd))["failed"], 0)
        self.write(series(conductivity=20))
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertEqual(report["failed"], 1)
        self.assertAlmostEqual(report["rows"][0]["lambda_relative_residual"], 0.2)
        self.assertIsNone(audit(self.data)["failed"])
        self.write(series()[:-1])
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
