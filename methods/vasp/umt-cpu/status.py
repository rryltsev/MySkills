"""Correlate allocation state with durable application markers on shared storage."""
import argparse
import datetime
import json
from pathlib import Path
import re
import subprocess
import time


def receipt_id(receipt):
    """Accept only the single-job sbatch --parsable forms ID and ID;cluster."""
    match = re.fullmatch(r"([1-9][0-9]*)(?:;[^;\s]+)?", receipt.strip())
    return match.group(1) if match else None


def elapsed_seconds(value):
    days, _, clock = value.rpartition("-")
    seconds = 0
    for number in clock.split(":"):
        seconds = 60 * seconds + int(number)
    return int(days or 0) * 86400 + seconds


def inspect(run):
    intent = json.loads((run / "intent.json").read_text())
    receipt = run / "job.id"
    job = receipt_id(receipt.read_text()) if receipt.exists() else None
    if not job:
        # Query from the previous day to include UTC/local midnight differences.
        since = datetime.datetime.strptime(intent["utc"][:10], "%Y-%m-%d").date()
        since -= datetime.timedelta(days=1)
        rows = subprocess.check_output(["sacct", "-X", "-S", str(since), "-u", intent["user"],
                                        "--name=vasp-cpu", "-nP", "-o", "JobIDRaw,WorkDir%512"],
                                       universal_newlines=True)
        matches = [row.split("|")[0] for row in rows.splitlines()
                   if row.partition("|")[2].rstrip("|") == intent["directory"]]
        if len(matches) != 1:
            return {"state": "SUBMISSION_UNCONFIRMED", "utc": intent["utc"],
                    "directory": intent["directory"], "matches": matches}
        job = matches[0]
    if not job.isdigit():
        raise ValueError("Invalid job receipt")
    output = subprocess.check_output(
        ["sacct", "-X", "-j", job, "-nP", "-o", "JobIDRaw,State,ExitCode,ElapsedRaw,NodeList"],
        universal_newlines=True)
    record = next((s.split("|") for s in output.splitlines() if s.split("|")[0] == job), None)
    stages = (run / "stages.log").read_text().splitlines() if (run / "stages.log").exists() else []
    data = {"job": job, "last_marker": stages[-1] if stages else None}
    if record:
        _, state, code, elapsed, nodes = record[:5]
        data.update(state=state, exit=code, elapsed_s=int(elapsed), nodes=nodes)
        if state == "COMPLETED":
            valid = (code == "0:0" and any(s.endswith(" VALIDATED") for s in stages)
                     and (run / "result.json").is_file())
            data["accepted"] = valid
    if not record or record[1] in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING"):
        live = subprocess.run(["squeue", "-h", "-u", intent["user"], "-o", "%i|%T|%M|%R"],
                              stdout=subprocess.PIPE, universal_newlines=True, check=True)
        for line in live.stdout.splitlines():
            ident, state, elapsed, reason = line.strip().split("|", 3)
            if ident == job:
                data.update(state=state, elapsed_s=elapsed_seconds(elapsed), location=reason)
                break
        data.setdefault("state", "ACCOUNTING_PENDING")
    if data["state"] == "RUNNING" and not stages and data["elapsed_s"] >= 90:
        data["diagnosis"] = "RUNNING_WITHOUT_BATCH_MARKER"
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--watch", action="store_true",
                        help="Poll until completion, missing batch start, or 5 minutes without scheduler data")
    args = parser.parse_args()
    missing_since = {}
    while True:
        reports = [inspect(directory) for directory in args.runs]
        now = time.monotonic()
        for directory, report in zip(args.runs, reports):
            if args.watch and report["state"] == "ACCOUNTING_PENDING":
                elapsed = now - missing_since.setdefault(directory, now)
                if elapsed >= 300:
                    report.update(diagnosis="ACCOUNTING_TIMEOUT", missing_s=int(elapsed),
                                  directory=str(directory))
            else:
                missing_since.pop(directory, None)
            print(json.dumps(report, ensure_ascii=False), flush=True)
        if not args.watch:
            break
        if any("diagnosis" in r or r["state"] == "SUBMISSION_UNCONFIRMED" for r in reports):
            raise SystemExit(2)
        if all(r["state"] not in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "ACCOUNTING_PENDING")
               for r in reports):
            raise SystemExit(0 if all(r.get("accepted") for r in reports) else 1)
        time.sleep(30)


if __name__ == "__main__":
    main()
