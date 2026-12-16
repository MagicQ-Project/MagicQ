#!/bin/bash
#SBATCH --job-name=mq-environment-peer
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
src="$PWD/environment-$SLURM_JOB_ID"
mkdir -p "$src"
tar xf environment.tar.gz -C "$src"
cd "$src"
source <(sed '/^cd /d' hpc/applications-env.sh)
export bindir="$src/build"
module load amd/Anaconda/2023.3
export PYTHONNOUSERSITE=1 PYTHONPATH="$src/py" NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$src/cache"
tar xf ../deps.tar
tar xf ../quimb.tar
python -c 'import glob,zipfile; [zipfile.ZipFile(p).extractall("py") for p in glob.glob("*/*.whl")]'
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_environment magicq_unit_cell magicq_lattice magicq_full_update -j4
compare(){
    local name="$1-$2-$3-$4"
    "$bindir/magicq_environment" "$@" "$name.bin" > "$out/mq-$name.csv"
    python benchmarks/environment_peer.py "$@" "$name.bin" > "$out/peer-$name.csv"
}
pids=()
for spec in '8 2 8 8' '16 3 8 8' '8 4 4 8' '32 2 8 8';do
    compare $spec &
    pids+=("$!")
done
for chi in 8 16;do
    "$bindir/magicq_unit_cell" 2 2 2 "$chi" 24 > "$out/cell-$chi.csv" &
    pids+=("$!")
done
"$bindir/magicq_lattice" 64 2 16 >"$out/grid64.csv" &
pids+=("$!")
"$bindir/magicq_full_update" 6 2 24 >"$out/full.csv" &
pids+=("$!")
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
