#!/bin/bash
#SBATCH --job-name=mq-valid
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --time=00:10:00
source hpc/applications-env.sh
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_full_update magicq_sector_tests magicq_unit_cell magicq_sparse_grid -j4
"$bindir/magicq_sector_tests"
"$bindir/magicq_sparse_grid" > "$out/sparse.csv"
pids=()
for spec in '6 2 24' '4 2 24' '2 2 24 1' '2 2 24 2' '2 2 24 3'; do
    "$bindir/magicq_full_update" $spec > "$out/full-${spec// /-}.csv" &
    pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
"$bindir/magicq_unit_cell" 3 2 2 12 12 > "$out/cell-3x2.csv"
exit "$fail"
