"""Fit apparent activation energies to separate experimental viscosity series."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

K = 8.31446261815324 * math.log(10)  # kJ/mol per unit slope vs 1000/T
REQUIRED = {"paper", "sample", "composition_mol_pct", "pressure_GPa", "T_K", "eta_Pa_s"}


def components(pairs):
    result = {}
    for name, value in pairs:
        if not name.strip() or name != name.strip() or name in result:
            raise ValueError("missing, padded or duplicate oxide name")
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("expected nonnegative numeric mol percentages")
        result[name] = float(value)
    return result


def group(rows, tolerance):
    groups = defaultdict(list)
    for n, row in enumerate(rows, 2):
        try:
            if None in row or None in row.values():
                raise ValueError("wrong column count")
            paper, sample = row["paper"].strip(), row["sample"].strip()
            if not paper or not sample:
                raise ValueError("missing paper or sample")
            comp = json.loads(row["composition_mol_pct"], object_pairs_hook=components)
            if not isinstance(comp, dict) or not comp or abs(math.fsum(comp.values()) - 100) > tolerance:
                raise ValueError("check composition basis and sum in mol %")
            p = row["pressure_GPa"].strip()
            pressure = float(p) if p else None
            if pressure is not None and not math.isfinite(pressure):
                raise ValueError("non-finite pressure")
            t, eta = float(row["T_K"]), float(row["eta_Pa_s"])
            if not all(math.isfinite(v) and v > 0 for v in (t, eta)):
                raise ValueError("T_K and eta_Pa_s must be finite and positive")
            key = (row.get("scope", ""), paper, sample, tuple(sorted(comp.items())),
                   pressure, row.get("branch", ""))
            groups[key].append((t, math.log10(eta)))
        except (ValueError, OverflowError) as error:
            raise ValueError(f"record {n}: {error}") from error
    if not groups:
        raise ValueError("no measurements")
    return groups


def line(points):
    x = [1000 / t for t, _ in points]
    y = [v for _, v in points]
    x0, y0 = fmean(x), fmean(y)
    sxx = math.fsum((v - x0)**2 for v in x)
    if not math.isfinite(sxx) or sxx <= 0:
        raise ValueError("unresolved temperature span")
    b = math.fsum((u - x0) * (v - y0) for u, v in zip(x, y)) / sxx
    return x0, y0, b, sxx


def fit(points):
    points = sorted(points)
    n = len(points)
    if len({t for t, _ in points}) != n:
        raise ValueError("repeated T within series, resolve replicates or assign separate branches")
    result = dict(n=n, Tmin_K=points[0][0], Tmax_K=points[-1][0],
                  E_kJ_mol=None, SE_kJ_mol=None, RMSE_dex=None)
    if n == 1:
        return dict(result, status="single")
    x0, y0, b, sxx = line(points)
    flat = len({v for _, v in points}) == 1
    result.update(status="flat" if flat else "secant" if n == 2 else "fit",
                  Tref_K=1000 / x0, log10_eta_ref=y0, E_kJ_mol=K*b)
    if n >= 3 and not flat:
        residuals = [v - y0 - b * (1000 / t - x0) for t, v in points]
        rss = math.fsum(r*r for r in residuals)
        omit = [K*line(points[:i] + points[i+1:])[2] for i in range(n)]
        result.update(RMSE_dex=math.sqrt(rss / n), SE_kJ_mol=K*math.sqrt(rss / (n-2) / sxx),
                      E_omit_cold=omit[0], E_omit_hot=omit[-1],
                      max_abs_delta_E=max(abs(e - K*b) for e in omit),
                      residuals_dex=[(p[0], r) for p, r in zip(points, residuals)])
    return result


def analyze(stream, tolerance=0.5):
    rows = csv.DictReader(stream)
    fields = rows.fieldnames or []
    if not REQUIRED.issubset(fields) or len(set(fields)) != len(fields):
        raise ValueError("need distinct CSV columns including " + ", ".join(sorted(REQUIRED)))
    if not math.isfinite(tolerance) or not 0 <= tolerance < 100:
        raise ValueError("invalid absolute composition tolerance in mol %")
    output = []
    for (scope, paper, sample, comp, pressure, branch), points in group(rows, tolerance).items():
        try:
            data = fit(points)
        except ValueError as error:
            raise ValueError(f"{scope}/{paper}/{sample}/{branch}: {error}") from error
        output.append(dict(scope=scope, paper=paper, sample=sample,
                           composition_mol_pct=dict(comp), pressure_GPa=pressure, branch=branch, **data))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--sum-tolerance", type=float, default=0.5,
                        help="absolute tolerance around 100 mol % (default 0.5), no renormalization")
    args = parser.parse_args()
    try:
        with args.csv.open(encoding="utf-8-sig", newline="") as stream:
            print(json.dumps(analyze(stream, args.sum_tolerance), allow_nan=False, indent=2))
    except (ValueError, OSError, csv.Error, OverflowError) as error:
        parser.error(str(error))
