#!/bin/bash
#SBATCH --job-name=mq03-critical-chi10
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=02:00:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
build="$SLURM_SUBMIT_DIR/.referee-replica"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=-fopenmp
cmake --build "$build" --target magicq_mixed_prefix -j3
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PROC_BIND=close OMP_PLACES=cores
# The cap counts complex elements per replica buffer. Ten cores grant 15 GB
# under the partition's per-core memory rule and parallelize Eigen's products.
/usr/bin/time -v -o "$out/usage.txt" "$build/magicq_mixed_prefix" 80 1 10 1e-14 80 replica 100000000 > "$out/critical-80-10.csv"
echo CRITICAL_REPLICA_OK
