#!/bin/bash
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load amd/gcc_compiler/13.2.0
set -u
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p results
out="results/$1-$SLURM_JOB_ID"
exec >"$out.log" 2>&1
echo "Job $SLURM_JOB_ID allocated $SLURM_CPUS_PER_TASK cores"
g++ -dumpfullversion
lscpu | grep 'Model name'
if [[ $1 == smoke ]]; then
    g++ -O3 -march=znver2 -std=c++17 -ffunction-sections -fdata-sections -Wl,--gc-sections -pthread \
        -Iinclude -Isrc moments.cpp src/magic/moments.cpp src/parallel/workers.cpp -o measure
fi
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    ./measure "$1" "$SLURM_CPUS_PER_TASK" > "$out.csv"
echo "PASS"
