#!/bin/bash
#SBATCH --job-name=mq03-edge-rest
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=23
#SBATCH --time=01:25:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
# Only these seeds had incomplete trajectories at the first allocation's end.
# Each is recomputed from its initial condition to preserve the RNG stream.
for seed in 733 736 748 755 757 761 764 765 766 767 768 769 770 771 772 773 774 775 776 777 778 779 780; do echo "$seed"; done |
  xargs -n1 -P "$SLURM_CPUS_PER_TASK" bash -c '"$bindir/magicq_mpemba" 52 5 24 256 "$1" 1e-14 > "$out/edge-52-5-24-256-$1.csv"' _
echo STUDY_OK
