"""Offline checks of the provenance CLI using synthetic observations."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "skills/audit-metallurgy/scripts/check_sources.py"


class TestSourceCheck(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.source = Path(work.name) / "original.csv"
        self.source.write_bytes(b"T,eta,density\n1400,0.045,3000\n")
        self.records = Path(work.name) / "observations.jsonl"
        self.sha = hashlib.sha256(self.source.read_bytes()).hexdigest()

    def row(self, key, locator="row 2"):
        return json.dumps({"record_id": key, "provenance": {
            "artifact_sha256": self.sha, "locator": locator}})

    def run_check(self, lines, code):
        self.records.write_text("\n".join(lines), encoding="utf-8")
        run = subprocess.run([sys.executable, SCRIPT, self.records, self.source],
                             text=True, capture_output=True)
        self.assertEqual(run.returncode, code, run.stderr or run.stdout)
        return json.loads(run.stdout)

    def test_shared_locator_is_a_review_hint(self):
        report = self.run_check([self.row("density"), self.row("viscosity")], 0)
        self.assertEqual(report["matched_sha256"], 2)
        self.assertEqual(report["shared_locator_lines"], [[1, 2]])

    def test_same_filename_different_bytes(self):
        self.source.write_bytes(b"T,eta,density\n1400,0.45,3000\n")
        report = self.run_check([self.row("A")], 1)
        self.assertEqual(report["errors"], [[1, "unmatched_sha256"]])

    def test_bad_lines_do_not_hide_later_problems(self):
        report = self.run_check(["{", self.row("A"), "", self.row("A", " ")], 1)
        self.assertEqual(report["errors"], [[1, "invalid_json"], [4, "duplicate_id", 2],
                                            [4, "missing_locator"]])

    def test_empty_batch_cannot_pass(self):
        self.assertEqual(self.run_check([], 1)["errors"], [[None, "empty_batch"]])
