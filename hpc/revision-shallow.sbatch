#!/bin/bash
#SBATCH --job-name=mq03-shallow
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:15:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
bash applications/run_extensions.sh "$bindir" "$out" "$SLURM_CPUS_PER_TASK" shallow
echo STUDY_OK
