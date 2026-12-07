#!/bin/bash
#SBATCH --job-name=mq03-cpc-long-xor
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:30:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
module load amd/Anaconda/2023.3
export PYTHONPATH="$SLURM_SUBMIT_DIR/.cpu03-python/site"
build="$SLURM_SUBMIT_DIR/.release03-build"
srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores python benchmarks/referee_suites.py long-xor "$build" "$out" --label AMD_EPYC_7H12
echo LONG_XOR_OK
