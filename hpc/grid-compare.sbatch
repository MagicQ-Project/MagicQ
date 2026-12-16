#!/bin/bash
#SBATCH --job-name=mq-grid-peer
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
src="$PWD/grid-$SLURM_JOB_ID"
mkdir -p "$src"
tar xf grid.tar.gz -C "$src"
cd "$src"
source <(sed '/^cd /d' hpc/applications-env.sh)
export bindir="$src/build"
module load amd/Anaconda/2023.3
export PYTHONNOUSERSITE=1 PYTHONPATH="$src/py" NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$src/cache"
tar xf ../deps.tar
tar xf ../quimb.tar
python -c 'import glob,zipfile; [zipfile.ZipFile(p).extractall("py") for p in glob.glob("*/*.whl")]'
python benchmarks/grid_peer.py 2 2 1
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_grid_compare magicq_charge_grid_tests -j4
"$bindir/magicq_charge_grid_tests"
compare(){
 "$bindir/magicq_grid_compare" "$@" > "$out/mq-$1-$2.csv"
 python benchmarks/grid_peer.py "$@" > "$out/peer-$1-$2.csv"
}
pids=()
for spec in '4 3 3' '8 2 8' '6 4 4' '16 3 4';do
 compare $spec &
 pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
