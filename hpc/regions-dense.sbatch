#!/bin/bash
#SBATCH --job-name=mq08dense
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:32:00
#SBATCH --output=dense-%j.log
source hpc/applications-env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
for spec in 'state 8 3' 'state 12 3' 'state 14 3' 'rank2 10 3' 'rank2 12 3' 'rank2 13 3' 'state 16 2' 'state 17 1' 'state 18 1'; do
  read kind n reps <<<"$spec"
  for seed in 1941 1942 1943 1944 1945; do
    /usr/bin/time -f '%M' -o "$out/peak-$kind-$n-$seed.kib" ./bench "$kind" "$n" "$seed" "$reps" "$SLURM_CPUS_PER_TASK" > "$out/$kind-$n-$seed.csv"
    echo "OK $kind $n $seed"
  done
done
