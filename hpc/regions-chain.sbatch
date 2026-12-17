#!/bin/bash
#SBATCH --job-name=mq08chain
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --time=00:25:00
#SBATCH --output=chain-%j.log
source hpc/applications-env.sh
export OMP_NUM_THREADS=1
run() {
 local seed=$1
 for spec in '32 4 2 3' '128 8 2 3' '256 8 2 3' '1024 16 2 3' '65536 16 2 1' '32 4 3 3' '64 6 4 3' '128 8 4 1' '256 8 4 1' '256 256 2 1'; do
    read n length depth repeats <<<"$spec"
    ./chain "$n" "$length" "$depth" "$seed" "$repeats" 3 > "$out/chain-$seed-$n-$length-$depth.csv" || return 1
    echo "OK $seed $spec"
 done
}
pids=()
for seed in 1941 1942 1943 1944 1945; do run "$seed" & pids+=("$!"); done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
