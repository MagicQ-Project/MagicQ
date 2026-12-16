#!/bin/bash
#SBATCH --job-name=mq-charge
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --time=00:15:00
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
src="$PWD/charge-$SLURM_JOB_ID"
mkdir -p "$src"
tar xf charge.tar.gz -C "$src"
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
cmake --build "$bindir" --target magicq_charge magicq_charge_grid_tests -j5
"$bindir/magicq_charge_grid_tests"
compare(){
    "$bindir/magicq_charge" "$@" > "$out/mq-$1-$2.csv"
    python benchmarks/charge_peer.py "$@" > "$out/peer-$1-$2.csv"
}
compare 64 16 64 3 & a=$!
compare 32 40 256 3 & b=$!
compare 128 24 128 3 & c=$!
/usr/bin/time -f "%e %M" -o "$out/stress.rss" "$bindir/magicq_charge" 48 56 512 0 >"$out/stress.csv" & d=$!
"$bindir/magicq_charge" 512 24 128 0 >"$out/long.csv" & e=$!
fail=0
for pid in $a $b $c $d $e; do wait "$pid" || fail=1; done
exit "$fail"
