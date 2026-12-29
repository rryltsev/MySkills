"""Fit a static third-order Birch–Murnaghan E(V) scan using NumPy."""
import argparse
import json

import numpy as np
from numpy.polynomial import Polynomial


EV_A3_TO_GPA = 160.2176634


def fit_bm3(volume, energy, pressure_gpa=None, cubic_atoms=None):
    """Inputs are per atom in angstrom^3 and eV. Pressure is positive in compression."""
    v, e = np.asarray(volume, dtype=float), np.asarray(energy, dtype=float)
    if v.ndim != 1 or v.shape != e.shape or len(v) < 5:
        raise ValueError("need at least five volume-energy pairs")
    if not np.isfinite(v).all() or not np.isfinite(e).all() or np.any(v <= 0):
        raise ValueError("expected positive volumes and finite volumes and energies")
    order = np.argsort(v)
    v, e = v[order], e[order]
    if np.any(np.diff(v) == 0):
        raise ValueError("duplicate volumes: inspect repeated measurements first")
    if min(e[0], e[-1]) <= e.min():
        raise ValueError("measured minimum must be inside the volume scan")

    # BM3 is exactly cubic in z. Polynomial.fit rescales the domain for conditioning.
    ref = np.median(v)
    z = (ref / v) ** (2 / 3)
    offset = e.min()
    poly, diagnostics = Polynomial.fit(z, e - offset, 3, full=True)
    if diagnostics[1] != 4:
        raise ValueError("volume grid is numerically rank deficient")
    # At B'=4 the cubic coefficient vanishes. A tiny fitted cubic term can
    # put the second root far away and spoil a simultaneous root solve.
    # A quadratic derivative crossing from - to + has one root in this bracket.
    gradient = poly.deriv()
    lo, hi = z.min(), z.max()
    if not gradient(lo) < 0 < gradient(hi):
        raise ValueError("BM3 needs a single minimum inside the scan; inspect phase and range")
    for _ in range(64):
        z0 = (lo + hi) / 2
        if z0 == lo or z0 == hi:
            break
        if gradient(z0) < 0:
            lo = z0
        else:
            hi = z0
    v0 = ref * z0 ** (-1.5)
    # At the stationary point B0 = V0 E''(V0). Match quadratic and cubic
    # coefficients in (z/z0 - 1) to obtain the dimensionless pressure derivative.
    curvature = poly.deriv(2)(z0)
    if not np.isfinite(curvature) or curvature <= 0:
        raise ValueError("nonpositive or unresolved curvature at the fitted minimum")
    b0 = 4 * z0**2 * curvature / (9 * v0)
    bp = 4 + (2 / 3) * z0 * poly.deriv(3)(z0) / curvature
    errors = 1000 * ((e - offset) - poly(z))
    pressure = EV_A3_TO_GPA * (2 / 3) * z * poly.deriv()(z) / v
    result = dict(points=len(v), V0_A3_atom=float(v0), E0_eV_atom=float(offset + poly(z0)),
                  B0_GPa=float(b0 * EV_A3_TO_GPA), Bprime=float(bp),
                  rmse_meV_atom=float(np.sqrt(np.mean(errors**2))),
                  volumes_A3_atom=v.tolist(), residuals_meV_atom=errors.tolist(),
                  pressure_fit_GPa=pressure.tolist())
    if cubic_atoms is not None:
        if not isinstance(cubic_atoms, int) or cubic_atoms <= 0:
            raise ValueError("cubic atom count must be a positive integer")
        result["a0_A"] = float((cubic_atoms * v0) ** (1 / 3))
    if pressure_gpa is not None:
        measured = np.asarray(pressure_gpa, dtype=float)
        if measured.shape != v.shape or not np.isfinite(measured).all():
            raise ValueError("expected one finite pressure per volume")
        result["pressure_residuals_GPa"] = (measured[order] - pressure).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", help="whitespace-delimited, # comments, columns start at 1")
    parser.add_argument("--volume", type=int, default=1, help="volume column in angstrom^3")
    parser.add_argument("--energy", type=int, default=2, help="energy column in eV")
    parser.add_argument("--basis-atoms", type=int, required=True, help="divide both V and E by N")
    parser.add_argument("--cubic-atoms", type=int, help="atoms in conventional cubic unit cell")
    parser.add_argument("--pressure", type=int, help="pressure column, positive in compression")
    parser.add_argument("--pressure-unit", choices=("bar", "GPa"))
    parser.add_argument("--trim", type=int, default=0, help="repeat after dropping K points per edge")
    args = parser.parse_args()
    columns = [args.volume, args.energy]
    if (args.pressure is None) != (args.pressure_unit is None):
        parser.error("specify both --pressure and --pressure-unit")
    if args.pressure is not None:
        columns.append(args.pressure)
    if min(columns) < 1 or len(columns) != len(set(columns)):
        parser.error("use distinct positive column numbers")
    if args.basis_atoms < 1 or args.trim < 0:
        parser.error("--basis-atoms must be positive and --trim must be nonnegative")
    try:
        table = np.loadtxt(args.table, usecols=[c - 1 for c in columns], ndmin=2)
        table[:, :2] /= args.basis_atoms
        if args.pressure_unit == "bar":
            table[:, 2] *= 1e-4
        table = table[table[:, 0].argsort()]
        report = {"full": fit_bm3(*table.T, cubic_atoms=args.cubic_atoms)}
        if args.trim:
            report["trimmed"] = fit_bm3(*table[args.trim:-args.trim].T, cubic_atoms=args.cubic_atoms)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
