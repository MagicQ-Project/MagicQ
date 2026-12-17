#!/bin/bash
#SBATCH --job-name=mq08encoded
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:32:00
#SBATCH --output=encoded-%j.log
source hpc/applications-env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
g++ -O3 -std=c++17 -Iinclude benchmarks/regions_encoded.cpp -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o encoded
for pairs in 5 10; do
    /usr/bin/time -f '%M' -o "$out/peak-$pairs.kib" ./encoded "$pairs" "$SLURM_CPUS_PER_TASK" > "$out/encoded-$pairs.csv"
    echo "OK $pairs pairs"
done
