#!/bin/bash
#SBATCH --job-name=mq03-replica-pilot
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
build="$SLURM_SUBMIT_DIR/.referee-replica"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-fopenmp
cmake --build "$build" --target magicq_mixed_prefix -j3
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=close OMP_PLACES=cores
/usr/bin/time -v -o "$out/usage.txt" "$build/magicq_mixed_prefix" 18 1 6 1e-14 15 replica 2000000 > "$out/pilot.csv"
echo REPLICA_PILOT_OK
