#!/bin/bash
#SBATCH --job-name=mq08long
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --time=00:12:00
#SBATCH --output=long-%j.log
source hpc/applications-env.sh
g++ -O3 -std=c++17 -Iinclude benchmarks/regions_chain.cpp -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o chain_large
large_intervals() {
  local seed=$1
  for spec in '262144 7 2' '1024 8 4'; do
    read n length depth <<<"$spec"
    ./chain_large "$n" "$length" "$depth" "$seed" 1 3 > "$out/chain-$seed-$n-$length-$depth.csv" || return 1
    echo "OK $seed $spec"
  done
}
pids=()
for seed in 1941 1942 1943 1944 1945; do large_intervals "$seed" & pids+=("$!"); done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
