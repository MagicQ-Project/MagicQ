#!/bin/bash
#SBATCH --job-name=mq08limit
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:25:00
#SBATCH --output=limit-%j.log
source hpc/applications-env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
g++ -O3 -std=c++17 -Iinclude -Isrc benchmarks/regions_dense.cpp -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o bench_limit
for spec in 'state 19'; do
    read kind n <<<"$spec"
    seed=1941
    /usr/bin/time -f '%M' -o "$out/peak-$kind-$n-$seed.kib" ./bench_limit "$kind" "$n" "$seed" 1 "$SLURM_CPUS_PER_TASK" --cold > "$out/$kind-$n-$seed.csv"
    echo "OK $kind $n"
done
