#!/bin/bash
#SBATCH --job-name=mq03-cpc-hadamag
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:35:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
source hpc/hadamag-env.sh
: "${hada_project:?a pinned HadaMAG project is required}"
srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores python benchmarks/referee_suites.py hadamag "$build" "$out" --label AMD_EPYC_7H12 --project "$hada_project" --julia "$julia_bin" --revision "$rev"
echo REFEREE_HADAMAG_OK
