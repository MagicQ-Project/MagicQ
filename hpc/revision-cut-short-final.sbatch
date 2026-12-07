#!/bin/bash
#SBATCH --job-name=mq03-short-final
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:50:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
# Only the two short-range trajectories whose final layer was missing.
# Four allocated cores provide 6 GB for two independent single-threaded jobs.
# Repeat the original RNG stream from the beginning. The collector verifies
# their common rows against both earlier allocations before extending them.
printf '%s\n' 732 736 |
    xargs -n1 -P2 bash -c 'stdbuf -oL "$bindir/magicq_mpemba" 48 5 20 1200 "$1" 1e-14 > "$out/edge-48-5-20-1200-$1.csv"' _
echo STUDY_OK
