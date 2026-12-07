#!/bin/bash
#SBATCH --job-name=mq-clock
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:40:00
#SBATCH --output=mq-paper-%j.out
source hpc/applications-env.sh
# Private name keeps the executable used by the full-period job intact.
"$CXX" -O3 -std=c++17 -Iinclude applications/diffusion.cpp -L"$bindir" -lmagicq -Wl,-rpath,"$bindir" -o "$out/odd"
seq 4100 4179 | xargs -n1 -P "$SLURM_CPUS_PER_TASK" bash -c '"$out/odd" 16 65535 "$1" odd-sublayers > "$out/odd-$1.csv"' _
echo STUDY_OK
