"""Match thermal measurements by sample and temperature and compare with tabulated QHA Cp."""
import argparse
from bisect import bisect_left
import csv
import json
import math
from pathlib import Path


HEADER = ["sample", "T_K", "quantity", "value", "unit"]
# D in mm2/s, rho in g/cm3 and Cp in J/(g K) multiply directly to W/(m K).
FACTORS = {
    "D": {"mm2/s": 1.0, "m2/s": 1e6},
    "rho": {"g/cm3": 1.0, "kg/m3": 1e-3},
    "Cp": {"J/(g*K)": 1.0, "J/(kg*K)": 1e-3},
    "lambda": {"W/(m*K)": 1.0},
}


def read_table(path, background=False):
    """Return one complete record per sample and exact temperature."""
    groups = {}
    required = {"Cp"} if background else set(FACTORS)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError(f"{path}: expected {','.join(HEADER)}")
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if len(row) != len(HEADER):
                raise ValueError(f"{where}: expected {len(HEADER)} columns")
            sample, temp, q, raw, unit = (s.strip() for s in row)
            if q not in required or unit not in FACTORS[q]:
                raise ValueError(f"{where}: unexpected quantity or unit {q} [{unit}]")
            try:
                t, v = float(temp), float(raw) * FACTORS[q][unit]
            except ValueError as exc:
                raise ValueError(f"{where}: invalid temperature or value") from exc
            if not sample or not math.isfinite(t) or not math.isfinite(v):
                raise ValueError(f"{where}: missing sample or non-finite number")
            if min(t, v) < 0 or (not background and min(t, v) == 0):
                raise ValueError(f"{where}: require positive measurements or nonnegative QHA data")
            values = groups.setdefault((sample, t), {})
            if q in values:
                raise ValueError(f"{where}: duplicate {q} for {sample} at {t} K")
            values[q] = v
    if not groups:
        raise ValueError(f"{path}: empty table")
    for (sample, t), values in groups.items():
        missing = required - values.keys()
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)} for {sample} at {t} K")
    return groups


def baseline(t, grid):
    if not grid:
        return "no_sample", None, None
    i = bisect_left(grid, (t,))
    if i < len(grid) and grid[i][0] == t:
        return "exact", grid[i][1], [t, t]
    if i == 0 or i == len(grid):
        return "outside_grid", None, None
    (lo, a), (hi, b) = grid[i - 1], grid[i]
    return "interpolated", a + (b - a) * ((t - lo) / (hi - lo)), [lo, hi]


def audit(measurements, qha=None, rtol=None):
    if rtol is not None and (not math.isfinite(rtol) or rtol < 0):
        raise ValueError("rtol must be nonnegative and finite")
    observed = read_table(measurements)
    grids = {}
    if qha is not None:
        for (sample, t), values in sorted(read_table(qha, background=True).items()):
            grids.setdefault(sample, []).append((t, values["Cp"]))
    rows = []
    failed = 0
    for (sample, t), values in sorted(observed.items()):
        d, rho, cp, lam = (values[q] for q in ("D", "rho", "Cp", "lambda"))
        product = d * rho * cp
        relative = (lam - product) / lam
        if not math.isfinite(relative) or product <= 0:
            raise ValueError(f"{sample} at {t} K: invalid product or relative error")
        row = dict(sample=sample, T_K=t, D_mm2_s=d, rho_g_cm3=rho, Cp_J_gK=cp,
                   lambda_W_mK=lam, lambda_calc_W_mK=product,
                   lambda_residual_W_mK=lam - product, lambda_relative_residual=relative)
        if rtol is not None:
            row["within_tolerance"] = abs(relative) <= rtol
            failed += int(not row["within_tolerance"])
        if qha is not None:
            status, ref, bracket = baseline(t, grids.get(sample))
            row.update(qha_status=status, qha_bracket_K=bracket, Cp_qha_J_gK=ref,
                       Cp_residual_J_gK=None if ref is None else cp - ref)
        rows.append(row)
    return dict(rtol=rtol, failed=None if rtol is None else failed, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path, help="CSV with " + ",".join(HEADER))
    parser.add_argument("--qha", type=Path, help="matching Cp background in the same long format")
    parser.add_argument("--rtol", type=float, help="allowed |lambda - D*rho*Cp| / lambda")
    args = parser.parse_args()
    try:
        result = audit(args.measurements, args.qha, args.rtol)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
