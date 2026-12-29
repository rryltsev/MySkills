#!/bin/bash
# Two-node reproducer for the administrator, from a prepared private deployment.
set -euo pipefail
cd "$(dirname "$0")"
run=${1:?Usage: bash reproduce.sh runs/unique-name}
python3 submit.py --user "${UMT_USER:?Set the selected UMT login}" --partition apollo --mpi oneapi \
    --binary "${VASP_BIN:?Set the path to the licensed VASP executable}" \
    --inputs smoke --run "$run" --nodes 2 --ppn 1 --minutes 5
python3 status.py --watch "$run"
