#!/bin/bash
#SBATCH --job-name=mq-sector
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=7
#SBATCH --time=00:15:00
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
src="$PWD/sector-$SLURM_JOB_ID"
mkdir -p "$src"
tar xf sector.tar.gz -C "$src"
cd "$src"
source <(sed '/^cd /d' hpc/applications-env.sh)
export bindir="$src/build"
module load amd/Anaconda/2023.3
export PYTHONNOUSERSITE=1
tar xf ../deps.tar
python -c 'import glob,zipfile,os; [zipfile.ZipFile(p).extractall(os.environ["bindir"]+"/py") for p in glob.glob("wheels/*.whl")]'
export PYTHONPATH="$bindir/py"
python benchmarks/charge_peer.py 8 2 8 0
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_sector magicq_charge_grid_tests -j5
"$bindir/magicq_charge_grid_tests"
compare(){
    local name="$1-$2-$3-$4"
    /usr/bin/time -f '%e %M' -o "$out/$name.rss" "$bindir/magicq_sector" "$@" > "$out/mq-$name.csv"
    if [[ $5 -gt 0 ]];then python benchmarks/sector_peer.py "$@" > "$out/peer-$name.csv";fi
}
pids=()
for spec in 'dmrg 24 32 8 3' 'dmrg 48 48 8 3' 'tdvp 32 64 16 3' 'tdvp 128 64 8 3' 'dmrg 128 64 10 0' 'tdvp 256 64 20 0' 'dmrg 64 128 10 0'; do
    compare $spec &
    pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
