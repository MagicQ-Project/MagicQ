#!/bin/bash
#SBATCH --job-name=mq03-cut-rest
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=01:55:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
# Five independent large-bond contractions. The reservation provides 15 GB
# shared RAM for two replicated MPS and dense Schmidt workspaces per process.
# The first allocation completed the other 21 trajectories in this grid.
{
    for seed in 732 733 736; do echo "48 5 20 1200 $seed 1e-14"; done
    for seed in 731 732; do echo "48 1.5 4 1200 $seed 1e-14"; done
} | xargs -n6 -P5 bash -c 'stdbuf -oL "$bindir/magicq_mpemba" "$@" > "$out/edge-$1-$2-$3-$4-$5.csv"' _
echo STUDY_OK
