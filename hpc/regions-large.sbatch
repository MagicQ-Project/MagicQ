#!/bin/bash
#SBATCH --job-name=mq08large
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:21:00
#SBATCH --output=large-%j.log
source hpc/applications-env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
g++ -O3 -std=c++17 -Iinclude -Isrc benchmarks/regions_dense.cpp -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o bench_large
kind=rank2
for n in 14 15 16; do
  for seed in 1941 1942 1943 1944 1945; do
    /usr/bin/time -f '%M' -o "$out/peak-$kind-$n-$seed.kib" ./bench_large "$kind" "$n" "$seed" 1 "$SLURM_CPUS_PER_TASK" > "$out/$kind-$n-$seed.csv"
    echo "OK $kind $n $seed"
  done
done
