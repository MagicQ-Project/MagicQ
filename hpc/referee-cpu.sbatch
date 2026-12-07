#!/bin/bash
#SBATCH --job-name=mq03-cpc-timing
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:15:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
module load amd/Anaconda/2023.3
build="$SLURM_SUBMIT_DIR/.release03-build"
cmake --build "$build" --target magicq_mps_bench -j2
export PYTHONPATH="$build/aer-python:$SLURM_SUBMIT_DIR/.cpu03-python/site"
srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores python benchmarks/referee_suites.py external "$build" "$out" --label AMD_EPYC_7H12
echo REFEREE_CPU_OK
