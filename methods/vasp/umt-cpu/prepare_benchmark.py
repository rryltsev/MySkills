"""Make the fixed 32-atom AlTi scaling case from the supplied four-atom smoke case."""
import argparse
import itertools
from pathlib import Path
import shutil


def prepare(smoke, out):
    lines = (smoke / "POSCAR").read_text().splitlines()
    if lines[5:8] != ["Al Ti", "2 2", "Direct"] or len(lines) != 12:
        raise ValueError("Expected the supplied four-atom AlTi test cell")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    output = ["Distorted AlTi 2x2x2", "1"]
    for line in lines[2:5]:
        output.append(" ".join(str(2 * float(v)) for v in line.split()))
    output.extend(["Al Ti", "16 16", "Direct"])
    for line in lines[8:]:
        point = list(map(float, line.split()))
        for shift in itertools.product(range(2), repeat=3):
            output.append(" ".join(str((x + n) / 2) for x, n in zip(point, shift)))
    (out / "POSCAR").write_text("\n".join(output) + "\n")
    incar = (smoke / "INCAR").read_text().replace("NCORE = 1", "NCORE = 2")
    (out / "INCAR").write_text(incar + "\nNBANDS = 144\nNWRITE = 1\n")
    (out / "KPOINTS").write_text("Gamma mesh\n0\nGamma\n2 2 2\n0 0 0\n")
    shutil.copyfile(str(smoke / "POTCAR"), str(out / "POTCAR"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.smoke, args.output)
