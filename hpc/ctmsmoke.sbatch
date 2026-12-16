#!/bin/bash
#SBATCH --job-name=mq-ctmsmoke
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
src="$PWD/ctmsmoke-$SLURM_JOB_ID"
mkdir -p "$src"
tar xf ctmsmoke.tar.gz -C "$src"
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
cmake --build "$bindir" --target magicq_ctm -j4
"$bindir/magicq_ctm" 2 2 2 8 8 1 smoke.bin >"$out/mq.csv"
python benchmarks/ctm_peer.py 2 2 2 8 8 1 smoke.bin >"$out/peer.csv"
