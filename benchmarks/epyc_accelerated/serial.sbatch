#!/bin/bash
#SBATCH --job-name=mq-mom-serial
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:04:00
#SBATCH --output=mq-%j.out
bash run.sh serial
