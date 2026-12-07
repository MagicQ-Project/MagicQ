#!/bin/bash
#SBATCH --job-name=mq03-wide
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:20:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
bash applications/run_extensions.sh "$bindir" "$out" "$SLURM_CPUS_PER_TASK" wide
echo STUDY_OK
