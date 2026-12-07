#!/bin/bash
#SBATCH --job-name=mq03-cpc-bond-cost
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:45:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
module load amd/Anaconda/2023.3
build="$SLURM_SUBMIT_DIR/.release03-build"
export PYTHONPATH="$build/aer-python:$SLURM_SUBMIT_DIR/.cpu03-python/site"
cmake --build "$build" --target magicq_mps_bench magicq_tn_control magicq_mixed_prefix_bench -j1
python benchmarks/check_truncation.py "$build/magicq_mps_bench" "$out/truncated-blocks.csv"
python benchmarks/referee_networks.py "$build" "$out/network-cost.csv" --machine AMD_EPYC_7H12
echo REFEREE_BOND_OK
