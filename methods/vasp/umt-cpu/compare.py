"""Compare final labels from identical inputs and the same executable."""
import argparse
import json
import math
from pathlib import Path
import re

from status import inspect


def fingerprint(run):
    inputs = {}
    for line in (run / "inputs.sha256").read_text().splitlines():
        value, name = line.split("  ", 1)
        if name not in ("job.sh", "probe.c", "validate.py"):
            inputs[name] = value
    return inputs, (run / "binary.sha256").read_text().split()[0]


def read_labels(run):
    data = json.loads((run / "result.json").read_text())

    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

    if not isinstance(data, dict) or type(data.get("atoms")) is not int or data["atoms"] <= 0:
        raise ValueError("Invalid atom count in " + str(run))
    if not finite(data.get("free_energy_eV")):
        raise ValueError("Invalid free energy in " + str(run))
    for key, rows in (("forces_eV_A", data["atoms"]), ("stress_kbar", 3)):
        matrix = data.get(key)
        if not (isinstance(matrix, list) and len(matrix) == rows and
                all(isinstance(row, list) and len(row) == 3 and all(map(finite, row)) for row in matrix)):
            raise ValueError("Invalid {} in {}".format(key, run))
    return data


def compare(reference, candidate):
    if not all(inspect(p).get("accepted") for p in (reference, candidate)):
        raise ValueError("Both jobs must have completed validation and Slurm accounting")
    if fingerprint(reference) != fingerprint(candidate):
        raise ValueError("Input or binary hashes differ")
    a, b = read_labels(reference), read_labels(candidate)
    if a["atoms"] != b["atoms"]:
        raise ValueError("Atom counts differ")
    def bands(path):
        with (path / "OUTCAR").open(errors="replace") as stream:
            for line in stream:
                match = re.search(r"number of bands\s+NBANDS\s*=\s*(\d+)", line)
                if match:
                    return int(match.group(1))
        raise ValueError("Missing effective NBANDS in " + str(path))
    nref, ntest = bands(reference), bands(candidate)
    def maximum(key):
        return max(abs(x - y) for u, v in zip(a[key], b[key]) for x, y in zip(u, v))
    energy = abs(a["free_energy_eV"] - b["free_energy_eV"]) / a["atoms"]
    force = maximum("forces_eV_A")
    stress = maximum("stress_kbar")
    return dict(run=candidate.name, reference_nbands=nref, candidate_nbands=ntest,
                delta_F_eV_atom=energy, max_delta_force_eV_A=force, max_delta_stress_kbar=stress,
                passed=nref == ntest and energy <= 1e-6 and force <= 1e-5 and stress <= 1e-3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    reports = [compare(args.reference, p) for p in args.candidates]
    print(json.dumps(reports, indent=2))
    raise SystemExit(0 if all(r["passed"] for r in reports) else 1)
