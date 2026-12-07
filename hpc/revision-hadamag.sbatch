#!/bin/bash
#SBATCH --job-name=mq03-hada-cpu
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
source hpc/hadamag-env.sh
run_hadamag --qubits 6 8 10 12 14 16 --rounds 7
cat "$out/measurements/environment.json"
echo HADAMAG_RUN_OK
