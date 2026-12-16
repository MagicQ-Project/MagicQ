#!/bin/bash
#SBATCH --job-name=mq-ctmscale
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
src="$PWD/ctmscale-$SLURM_JOB_ID"
mkdir -p "$src"
tar xf ctmscale.tar.gz -C "$src"
cd "$src"
source <(sed '/^cd /d' hpc/applications-env.sh)
export bindir="$src/build"
module load amd/Anaconda/2023.3
export PYTHONNOUSERSITE=1
tar xf ../deps.tar
python -c 'import glob,zipfile,os; [zipfile.ZipFile(p).extractall(os.environ["bindir"]+"/py") for p in glob.glob("wheels/*.whl")]'
tar xf ../ypeer.tar.gz
export PYTHONPATH="$src/peer:$bindir/py"
python -c 'import numpy,scipy,yastn.tn.fpeps;print(numpy.__version__,scipy.__version__)'
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_ctm magicq_ctm_tests -j5
"$bindir/magicq_ctm_tests"
run_case() {
    local key="$1-$2-$3-$4-$5"
    "$bindir/magicq_ctm" "$@" "$key.bin" >"$out/mq-$key.csv"
    if [[ $6 -gt 0 ]]; then
        python benchmarks/ctm_peer.py "$@" "$key.bin" >"$out/peer-$key.csv"
    fi
}
pids=()
for spec in '2 2 2 8 24 3' '2 2 2 16 24 3' '3 2 2 12 24 3' '2 2 3 12 18 3' '4 4 2 32 48 0' '2 2 4 24 40 0' '3 2 3 32 40 0' '2 2 2 64 48 0';do
    run_case $spec &
    pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
