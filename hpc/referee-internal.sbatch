#!/bin/bash
#SBATCH --job-name=mq03-cpc-kernels
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
module load amd/Anaconda/2023.3
build="$SLURM_SUBMIT_DIR/.release03-build"
export PYTHONPATH="$SLURM_SUBMIT_DIR/.cpu03-python/site"
cmake --build "$build" --target magicq_scalar_bench magicq_qutrit_bench magicq_mixed_prefix_bench -j2
srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores python benchmarks/referee_internal.py "$build" "$out" \
    --machine AMD_EPYC_7H12 --prior-prefix "$build/prior_prefix_bench"
echo REFEREE_INTERNAL_OK
