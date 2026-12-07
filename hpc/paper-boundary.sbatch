#!/bin/bash
#SBATCH --job-name=mq-boundary
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=00:45:00
#SBATCH --output=mq-paper-%j.out
source hpc/applications-env.sh
"$CXX" -O3 -std=c++17 -Iinclude applications/diffusion.cpp -L"$bindir" -lmagicq -Wl,-rpath,"$bindir" -o "$out/open_chain"
seq 4100 4179 | xargs -n1 -P "$SLURM_CPUS_PER_TASK" bash -c '"$out/open_chain" 16 65535 "$1" open-sublayers > "$out/open-$1.csv"' _
echo STUDY_OK
