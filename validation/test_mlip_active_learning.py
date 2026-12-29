"""Offline checks for MLIP acquisition scores, pool isolation and constrained ranking."""
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "skills/mlip-active-learning/scripts"
sys.path.insert(0, str(SCRIPTS))
from select_batch import select


def frame(key, parent, domain, *forces):
    models = {model: dict(ordered_id=key, forces=[[x, 0, 0] for x in values])
              for model, values in zip("ABCD", forces)}
    return dict(id=key, role="pool", parent=parent, domain=domain, natoms=len(forces[0]),
                predictions=models)


def packet(*frames, method="PAIR"):
    return dict(method=method, unit="eV/angstrom", models=list(frames[0]["predictions"]),
                quotas={"x": 1}, parent_cap=1, frames=list(frames))


class BatchSelection(unittest.TestCase):
    def test_pair_cli_and_duplicate_field(self):
        f = frame("f", "p", "x", [0, 2], [0, 5])
        f["predictions"]["B"]["forces"][1][1] = 4
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pool.json"
            path.write_text(json.dumps(packet(f)), encoding="utf-8")
            cmd = [sys.executable, str(SCRIPTS / "select_batch.py"), str(path)]
            result = json.loads(subprocess.check_output(cmd))
            self.assertEqual(result["ranking"][0]["score"], 5)
            self.assertEqual(result["ranking"][0]["atom0"], 1)
            self.assertEqual(result["input_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            path.write_text('{"A": 1, "A": 2}', encoding="utf-8")
            run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("Duplicate JSON field", run.stderr)
            self.assertFalse(run.stdout)

    def test_c4_population_variance(self):
        f = frame("f", "p", "x", [0, 7], [2, 7], [0, 7], [2, 7])
        row = select(packet(f, method="C4"))["ranking"][0]
        self.assertEqual(row["score"], 1.0)
        self.assertEqual(row["atom0"], 0)

    def test_heterogeneous_peaks_may_be_on_different_atoms(self):
        f = frame("f", "p", "x", [3, 0], [0, 6], [0, 0])
        data = packet(f, method="HET3")
        data["calibration_rmse"] = {"C": 2, "B": 2, "A": 1}
        row = select(data)["ranking"][0]
        self.assertEqual(row["atom0_by_model"], {"A": 0, "B": 1, "C": 1})
        self.assertAlmostEqual(row["unweighted"], math.sqrt(8))
        self.assertAlmostEqual(row["score"], math.sqrt(7))
        data["calibration_rmse"]["A"] = -1
        with self.assertRaises(ValueError):
            select(data)

    def test_isolation_and_alignment(self):
        for invalid in ({"role": "test"}, {"target_energy": 2.0}, {"natoms": 2}):
            f = frame("f", "p", "x", [0], [1])
            f.update(invalid)
            with self.assertRaises(ValueError):
                select(packet(f))
        for invalid in ({"ordered_id": "g"}, {"forces": [[0, 0, math.nan]]}, {"forces": [[0, 0]]}):
            f = frame("f", "p", "x", [0], [1])
            f["predictions"]["B"].update(invalid)
            with self.assertRaises(ValueError):
                select(packet(f))
        with self.assertRaises(ValueError):
            select(packet(f := frame("f", "p", "x", [0], [1]), f))

    def test_reserve_only_possible_parent_for_other_domain(self):
        data = packet(frame("first", "p", "x", [0], [10]), frame("b", "q", "x", [0], [9]),
                      frame("a", "r", "x", [0], [9]), frame("last", "p", "y", [0], [1]))
        data["quotas"]["y"] = 1
        self.assertEqual(select(data)["selected"], ["a", "last"])
        data["frames"].reverse()
        self.assertEqual(select(data)["selected"], ["a", "last"])
        data["quotas"]["x"] = 3
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            select(data)

    def test_flow_against_exhaustive_selection(self):
        rng = random.Random(812)
        for _ in range(75):
            rows = [frame(str(i), rng.choice("abcd"), rng.choice("xyz"), [0], [9-i])
                    for i in range(9)]
            data = packet(*rows)
            quotas = data["quotas"] = {d: rng.randint(1, 2) for d in "xyz"}
            cap = data["parent_cap"] = rng.randint(1, 2)
            first = next(([r["id"] for r in batch]
                          for batch in itertools.combinations(rows, sum(quotas.values()))
                          if Counter(r["domain"] for r in batch) == quotas
                          and max(Counter(r["parent"] for r in batch).values()) <= cap), None)
            if first is None:
                with self.assertRaisesRegex(ValueError, "Infeasible"):
                    select(data)
            else:
                self.assertEqual(select(data)["selected"], first)


if __name__ == "__main__":
    unittest.main()
