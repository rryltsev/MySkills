#!/bin/bash
set -eo pipefail
umask 077
mark() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" >> stages.log; }
mark "BATCH_STARTED job=$SLURM_JOB_ID host=$(hostname)"
trap 'rc=$?; mark "BATCH_EXIT rc=$rc"' EXIT
profile=$1
binary=$2
nodes=$3
ppn=$4
shift 4
export PATH=/usr/bin:/bin
export SLURM_EXPORT_ENV=ALL
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -s unlimited

# Confirm the batch shell and one Slurm process on every requested host before MPI.
scontrol show hostnames "$SLURM_JOB_NODELIST" > allocated.hosts
timeout -k 10s 50s srun --export=ALL --mpi=none -N "$nodes" -n "$nodes" --ntasks-per-node=1 \
    bash -c 'echo "$(hostname -s)"; for f in /sys/class/infiniband/*/ports/*/state; do
        [[ ! -r "$f" ]] || echo "$(hostname -s) $f $(cat "$f")" >&2
    done' > step.hosts 2> step.log
diff -u <(sort allocated.hosts) <(sort step.hosts)
mark SLURM_STEP_OK

case "$profile" in
    intel2019) intel=/opt/intel/compilers_and_libraries_2020.0.166/linux; kind=release ;;
    intel2017) intel=/opt/intel/compilers_and_libraries_2017.2.174/linux; kind=release_mt ;;
    oneapi) oneapi=/misc/umt_shared/opt/intel/oneapi ;;
    *) exit 2 ;;
esac
if [[ $profile == oneapi ]]; then
    mpi="$oneapi/mpi/2021.17"
    export I_MPI_ROOT="$mpi"
    mpilib="$mpi/lib"
    # Keep the classic MKL SONAMEs required by UMT's legacy VASP binaries available.
    classic=/opt/intel/compilers_and_libraries_2020.0.166/linux
    export LD_LIBRARY_PATH="$mpilib:$oneapi/mkl/2025.3/lib:$oneapi/compiler/2025.3/lib:$classic/mkl/lib/intel64"
else
    export I_MPI_ROOT="$intel/mpi"
    mpi="$I_MPI_ROOT/intel64"
    mpilib="$mpi/lib/$kind"
    export LD_LIBRARY_PATH="$mpilib:$mpi/lib:$intel/mkl/lib/intel64:$intel/compiler/lib/intel64_lin"
fi
export PATH="$mpi/bin:$PATH"
for library in "$@"; do
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$library"
done
unset FI_PROVIDER I_MPI_FABRICS I_MPI_OFI_PROVIDER FI_PROVIDER_PATH
if [[ $profile != intel2017 ]]; then
    export LD_LIBRARY_PATH="$mpi/libfabric/lib:$LD_LIBRARY_PATH"
    export FI_PROVIDER_PATH="$mpi/libfabric/lib/prov"
fi
case "$SLURM_JOB_PARTITION" in
    apollo)
        if [[ $profile != intel2017 ]]; then
            export FI_PROVIDER=tcp I_MPI_FABRICS=shm:ofi
        else
            export I_MPI_FABRICS=shm:tcp
        fi ;;
    tesla) ;;  # Use the transport chosen on the node; record its name from MPI startup.
    *) echo "Unsupported partition $SLURM_JOB_PARTITION" >&2; exit 2 ;;
esac
export I_MPI_PMI_LIBRARY=/usr/lib64/libpmi.so
export I_MPI_DEBUG=5
test -r "$I_MPI_PMI_LIBRARY"
sha256sum -c inputs.sha256 > verified-inputs.log
sha256sum "$binary" > binary.sha256
"$mpi/bin/mpicc" -cc=gcc -std=c99 -O2 probe.c -o probe
check_mpi() {
    ldd "$1" > "$2"
    if grep -q 'not found' "$2"; then cat "$2" >&2; return 1; fi
    local resolved
    resolved=$(awk '$1 == "libmpi.so.12" {print $3}' "$2")
    [[ -n $resolved && "$(readlink -f "$resolved")" == "$(readlink -f "$mpilib/libmpi.so.12")" ]]
}
check_mpi ./probe probe.ldd
check_mpi "$binary" vasp.ldd
env | grep -E '^(FI_PROVIDER|I_MPI_|SLURM_JOB_PARTITION|SLURM_JOB_NODELIST|OMP_NUM_THREADS|MKL_NUM_THREADS)' | sort > runtime.env
launch=(srun --export=ALL --kill-on-bad-exit=1 -N "$nodes" -n "$SLURM_NTASKS" --ntasks-per-node="$ppn" --cpus-per-task=1)
mark MPI_STARTED
if [[ $profile == oneapi && $SLURM_JOB_PARTITION == tesla ]]; then export UCX_LOG_LEVEL=info; fi
timeout -k 10s 75s "${launch[@]}" ./probe "$nodes" "$ppn" > mpi.log 2>&1
unset UCX_LOG_LEVEL
grep -q '^MPI_OK ' mpi.log
if [[ $SLURM_JOB_PARTITION == apollo && $nodes -gt 1 ]]; then
    grep -Eq 'libfabric provider: tcp|shm and tcp data transfer modes' mpi.log || {
        echo "Expected TCP on Apollo; inspect mpi.log" >&2
        exit 1
    }
fi
mark MPI_OK
mark VASP_STARTED
request_stop() {
    interrupted=1
    printf 'LSTOP = .TRUE.\n' > STOPCAR
    mark STOP_REQUESTED
}
trap request_stop USR1
"${launch[@]}" "$binary" > vasp.log 2>&1 &
launcher=$!
while true; do
    interrupted=0
    rc=0
    wait "$launcher" || rc=$?
    if ((rc == 138 && interrupted)); then continue; fi
    break
done
if ((rc != 0)); then exit "$rc"; fi
mark VASP_EXIT_0
python3 validate.py
mark VALIDATED
