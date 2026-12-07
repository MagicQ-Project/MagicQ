#!/bin/bash
#SBATCH --job-name=mq-diffusion
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=00:55:00
#SBATCH --output=mq-paper-%j.out
source hpc/applications-env.sh
bash applications/run_studies.sh "$bindir" "$out" "$SLURM_CPUS_PER_TASK" diffusion
echo STUDY_OK
