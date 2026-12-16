#!/bin/bash
#SBATCH --job-name=mq-mom-smoke
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:02:00
#SBATCH --output=mq-%j.out
bash run.sh smoke
