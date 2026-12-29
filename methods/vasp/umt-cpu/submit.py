"""Run on the UMT login host. Each directory identifies exactly one submission."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import subprocess

from status import receipt_id


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True, help="UMT login explicitly selected for this batch")
    parser.add_argument("--partition", choices=["apollo", "tesla"], required=True)
    parser.add_argument("--mpi", choices=["intel2017", "intel2019", "oneapi"], required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--ppn", type=int, required=True, help="MPI ranks per node")
    parser.add_argument("--minutes", type=int, required=True)
    parser.add_argument("--mem-per-cpu", default="1500M")
    parser.add_argument("--account", help="Slurm billing account, if required")
    parser.add_argument("--library-dir", type=Path, action="append", default=[],
                        help="Additional shared libraries required by this build, repeatable")
    parser.add_argument("--stop-before", type=int, default=0, metavar="SECONDS",
                        help="Ask VASP to stop after an ionic step before the Slurm time limit")
    args = parser.parse_args()
    if pwd.getpwuid(os.getuid()).pw_name != args.user:
        parser.error("Login does not match the selected UMT user")
    if min(args.nodes, args.ppn, args.minutes) < 1:
        parser.error("Nodes, ranks per node and minutes must be positive")
    if args.partition == "tesla" and args.mpi == "intel2019" and args.nodes > 1:
        parser.error("Intel MPI 2019 failed on two Tesla mlx4 nodes; see the qualification report")
    if not 0 <= args.stop_before < args.minutes * 60:
        parser.error("--stop-before must be smaller than the wall time")
    libraries = [path.resolve() for path in args.library_dir]
    if any(not path.is_dir() or ":" in str(path) for path in libraries):
        parser.error("Invalid library directory")
    binary = args.binary.resolve()
    if not binary.is_file() or not os.access(str(binary), os.X_OK):
        parser.error("VASP executable missing or not executable")
    inputs = args.inputs.resolve()
    names = {p.name for p in inputs.iterdir()}
    if not {"INCAR", "POSCAR", "POTCAR"} <= names:
        parser.error("INCAR, POSCAR and POTCAR are required")
    # Copy auxiliary scientific inputs, including restart files, from a clean input directory.
    reserved = {"job.sh", "validate.py", "probe.c", "probe", "inputs.sha256", "binary.sha256",
                "intent.json", "job.id", "job.id.tmp", "OUTCAR", "CONTCAR", "OSZICAR", "vasprun.xml",
                "result.json", "allocated.hosts", "step.hosts", "runtime.env", "STOPCAR"}
    if any(n in reserved or n.endswith((".log", ".ldd")) or not (inputs / n).is_file()
           or "\n" in n or "\\" in n for n in names):
        parser.error("Use a clean input directory containing only calculation input files")
    run = args.run.resolve()
    os.umask(0o077)
    run.mkdir(parents=True, exist_ok=False)
    bundle = Path(__file__).resolve().parent
    for name in sorted(names):
        shutil.copyfile(str(inputs / name), str(run / name))
    programs = ["job.sh", "validate.py", "probe.c"]
    for name in programs:
        shutil.copyfile(str(bundle / name), str(run / name))
    with (run / "inputs.sha256").open("w") as manifest:
        for name in sorted(names | set(programs)):
            manifest.write("{}  {}\n".format(digest(run / name), name))
    command = ["sbatch", "--parsable", "--no-requeue", "--export=NIL", "--job-name=vasp-cpu",
               "--partition=" + args.partition, "--nodes=" + str(args.nodes),
               "--ntasks=" + str(args.nodes * args.ppn), "--ntasks-per-node=" + str(args.ppn),
               "--cpus-per-task=1", "--mem-per-cpu=" + args.mem_per_cpu,
               "--time=" + str(args.minutes), "--output=slurm-%j.log"]
    if args.account:
        command.append("--account=" + args.account)
    if args.stop_before:
        command.append("--signal=B:USR1@{}".format(args.stop_before))
    command.extend(["job.sh", args.mpi, str(binary), str(args.nodes), str(args.ppn)])
    command.extend(str(path) for path in libraries)
    intent = dict(user=args.user, directory=str(run), utc=datetime.datetime.utcnow().isoformat()+"Z",
                  command=command, manifest_sha256=digest(run / "inputs.sha256"))
    (run / "intent.json").write_text(json.dumps(intent, indent=2) + "\n")
    receipt = subprocess.check_output(command, cwd=str(run), universal_newlines=True).strip()
    if not receipt_id(receipt):
        raise SystemExit("Invalid sbatch receipt. Use status.py to check {} before resubmitting.".format(run))
    pending = run / "job.id.tmp"
    pending.write_text(receipt + "\n")
    pending.replace(run / "job.id")
    print("{} {}".format(receipt, run), flush=True)


if __name__ == "__main__":
    main()
