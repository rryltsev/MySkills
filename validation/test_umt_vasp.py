"""Offline checks of the UMT CPU VASP submission and validation workflow."""
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
from subprocess import CompletedProcess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

BUNDLE = Path(__file__).resolve().parents[1] / "methods/vasp/umt-cpu"
sys.path.insert(0, str(BUNDLE))
import status
from compare import compare
from status import inspect
from validate import validate


class TestSubmit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.run_dir = root / "new run"
        self.binary = root / "vasp_std"
        self.binary.write_bytes(b"test only")
        inputs = root / "inputs"
        inputs.mkdir()
        for name in ("INCAR", "POSCAR", "POTCAR", "KPOINTS", "WAVECAR"):
            (inputs / name).write_bytes(("synthetic " + name).encode())
        self.argv = [str(BUNDLE / "submit.py"), "--user", "chosen_login",
                     "--partition", "apollo", "--mpi", "oneapi",
                     "--binary", str(self.binary), "--inputs", str(inputs),
                     "--run", str(self.run_dir), "--nodes", "2", "--ppn", "8",
                     "--minutes", "120", "--account", "billing_code", "--stop-before", "300"]
        self.pwd = Mock()
        self.umask = Mock()
        self.sbatch = Mock(return_value="12345;test-cluster\n")
        self.stderr = io.StringIO()

    def submit_as(self, login):
        self.pwd.getpwuid.return_value.pw_name = login
        with patch.dict(sys.modules, {"pwd": self.pwd}), \
                patch.object(os, "getuid", create=True, return_value=4321), \
                patch.object(os, "umask", self.umask), \
                patch.object(os, "access", return_value=True), \
                patch("subprocess.check_output", self.sbatch), \
                patch.object(sys, "argv", self.argv), \
                patch.object(sys, "stderr", self.stderr), \
                patch.object(sys, "stdout", io.StringIO()):
            runpy.run_path(self.argv[0], run_name="__main__")

    def test_wrong_uid_stops_before_staging_or_submission(self):
        with self.assertRaises(SystemExit) as error:
            self.submit_as("different_login")
        self.assertEqual(error.exception.code, 2)
        self.assertIn("Login does not match", self.stderr.getvalue())
        self.pwd.getpwuid.assert_called_once_with(4321)
        self.umask.assert_not_called()
        self.sbatch.assert_not_called()
        self.assertFalse(self.run_dir.exists())

    def test_invalid_sbatch_output_keeps_intent_without_resubmission(self):
        for index, receipt in enumerate(("", "123;cluster\nextra", "unavailable")):
            with self.subTest(receipt=receipt):
                self.run_dir = self.run_dir.with_name("case-" + str(index))
                self.argv[self.argv.index("--run") + 1] = str(self.run_dir)
                self.sbatch.reset_mock()
                self.sbatch.return_value = receipt
                with self.assertRaisesRegex(SystemExit, "status.py"):
                    self.submit_as("chosen_login")
                self.sbatch.assert_called_once()
                self.assertTrue((self.run_dir / "intent.json").is_file())
                self.assertFalse((self.run_dir / "job.id").exists())

    def test_selected_login_stages_one_job_with_distinct_billing_account(self):
        command = ["sbatch", "--parsable", "--no-requeue", "--export=NIL", "--job-name=vasp-cpu",
                   "--partition=apollo", "--nodes=2", "--ntasks=16", "--ntasks-per-node=8",
                   "--cpus-per-task=1", "--mem-per-cpu=1500M", "--time=120", "--output=slurm-%j.log",
                   "--account=billing_code", "--signal=B:USR1@300", "job.sh", "oneapi",
                   str(self.binary), "2", "8"]

        def confirm_staged(*args, **kwargs):
            run = self.run_dir
            self.assertFalse((run / "job.id").exists())
            intent = json.loads((run / "intent.json").read_text())
            self.assertEqual(intent["user"], "chosen_login")
            self.assertEqual(intent["command"], command)
            self.assertEqual(intent["directory"], str(run))
            manifest = run / "inputs.sha256"
            self.assertEqual(intent["manifest_sha256"], hashlib.sha256(manifest.read_bytes()).hexdigest())
            names = {"INCAR", "POSCAR", "POTCAR", "KPOINTS", "WAVECAR", "job.sh", "validate.py", "probe.c"}
            self.assertEqual(manifest.read_text().splitlines(), [
                hashlib.sha256((run / name).read_bytes()).hexdigest() + "  " + name
                for name in sorted(names)])
            return "12345;test-cluster\n"

        self.sbatch.side_effect = confirm_staged
        self.submit_as("chosen_login")
        self.umask.assert_called_once_with(0o077)
        self.sbatch.assert_called_once_with(command, cwd=str(self.run_dir), universal_newlines=True)
        self.assertEqual((self.run_dir / "job.id").read_text(), "12345;test-cluster\n")


class TestSlurmState(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        intent = dict(directory=temp.name, user="test_user", utc="2026-12-12T11:00:00Z")
        (self.run_dir / "intent.json").write_text(json.dumps(intent))

    def test_missing_batch_start_is_detected_from_live_controller(self):
        (self.run_dir / "job.id").write_text("123\n")
        live = CompletedProcess([], 0, stdout="123|RUNNING|2:05|apollo17\n")
        with patch("status.subprocess.check_output", return_value=""), patch("status.subprocess.run", return_value=live):
            state = inspect(self.run_dir)
        self.assertEqual(state["diagnosis"], "RUNNING_WITHOUT_BATCH_MARKER")

    def test_lost_receipt_recovers_by_workdir_without_resubmitting(self):
        rows = "222|/somewhere/else\n123|{}\n".format(self.run_dir)
        for receipt in (None, "", "not an ID"):
            with self.subTest(receipt=receipt):
                if receipt is not None:
                    (self.run_dir / "job.id").write_text(receipt)
                with patch("status.subprocess.check_output", side_effect=[rows, "123|COMPLETED|0:0|15|apollo17\n"]):
                    state = inspect(self.run_dir)
                self.assertEqual(state["job"], "123")
                self.assertFalse(state["accepted"])

    def test_watch_times_out_only_after_continuous_absence_from_both_sources(self):
        (self.run_dir / "job.id").write_text("123;cluster\n")
        empty = CompletedProcess([], 0, stdout="")
        pending = CompletedProcess([], 0, stdout="123|PENDING|0:00|priority\n")
        stdout = io.StringIO()
        with patch("sys.argv", ["status.py", "--watch", str(self.run_dir)]), \
                patch("sys.stdout", stdout), \
                patch("status.time.sleep"), \
                patch("status.time.monotonic", side_effect=[0, 270, 300, 570, 600]), \
                patch("status.subprocess.check_output", return_value=""), \
                patch("status.subprocess.run", side_effect=[empty, pending, empty, empty, empty]), \
                self.assertRaises(SystemExit) as exit_status:
            status.main()
        self.assertEqual(exit_status.exception.code, 2)
        reports = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(reports[1]["state"], "PENDING")
        self.assertEqual(len(reports), 5)
        self.assertEqual(reports[-1]["diagnosis"], "ACCOUNTING_TIMEOUT")
        self.assertEqual(reports[-1]["missing_s"], 300)
        self.assertEqual((self.run_dir / "job.id").read_text(), "123;cluster\n")
        with patch("status.subprocess.check_output", return_value="123|FAILED|1:0|15|apollo17\n"):
            self.assertEqual(inspect(self.run_dir)["state"], "FAILED")


class TestCompare(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.reference, self.candidate = (Path(temp.name) / name for name in ("ref", "test"))
        self.labels = dict(atoms=2, free_energy_eV=-3.0, forces_eV_A=[[0, 0, 0], [1, 2, 3]],
                           stress_kbar=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        for directory in (self.reference, self.candidate):
            directory.mkdir()
            (directory / "inputs.sha256").write_text("abc  INCAR\n")
            (directory / "binary.sha256").write_text("def  vasp_std\n")
            (directory / "OUTCAR").write_text("number of bands NBANDS = 18\n")
            (directory / "result.json").write_text(json.dumps(self.labels))

    @patch("compare.inspect", return_value={"accepted": True})
    def test_incomplete_or_nonfinite_output_cannot_pass(self, _inspect):
        self.assertTrue(compare(self.reference, self.candidate)["passed"])
        for field, value in (("forces_eV_A", [[0, 0, 0]]),
                             ("forces_eV_A", [[0, 0, 0], [1, 2, float("nan")]]),
                             ("stress_kbar", [[1, 0, 0], [0, 1, 0], [0, 0]]),
                             ("free_energy_eV", float("inf"))):
            with self.subTest(field=field, value=value):
                damaged = dict(self.labels, **{field: value})
                (self.candidate / "result.json").write_text(json.dumps(damaged))
                with self.assertRaisesRegex(ValueError, "Invalid"):
                    compare(self.reference, self.candidate)


class TestVaspOutputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        original = os.getcwd()
        self.addCleanup(os.chdir, original)
        os.chdir(temp.name)
        self.xml = """<modeling><parameters><i name="IBRION">2</i><i name="NSW">4</i></parameters>
        <atominfo><atoms>1</atoms></atominfo><calculation><energy><i name="e_fr_energy">-2</i></energy>
        <varray name="forces"><v>0 0 0</v></varray>
        <varray name="stress"><v>1 0 0</v><v>0 1 0</v><v>0 0 1</v></varray></calculation></modeling>"""
        Path("vasprun.xml").write_text(self.xml)

    def test_unconverged_relaxation(self):
        Path("OUTCAR").write_text("aborting loop because EDIFF is reached\nGeneral timing and accounting\n")
        with self.assertRaisesRegex(ValueError, "ionic stopping"):
            validate()

    def test_nan_and_unconverged_scf(self):
        Path("OUTCAR").write_text("reached required accuracy\nGeneral timing and accounting\n")
        with self.assertRaisesRegex(ValueError, "SCF convergence"):
            validate()
        Path("vasprun.xml").write_text(self.xml.replace("<v>1 0 0</v>", "<v>nan 0 0</v>"))
        with self.assertRaisesRegex(ValueError, "Nonfinite stress"):
            validate()


if __name__ == "__main__":
    unittest.main()
