#!/bin/bash
#SBATCH --job-name=mq-tn-scale
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:40:00
#SBATCH --output=mq-tn-%j.out
source hpc/applications-env.sh
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release -DMAGICQ_USE_BLAS=OFF
cmake --build "$bindir" --target magicq_tensor_scale magicq_grid_tests -j6
"$bindir/magicq_grid_tests"
run_case() {
    local name="$1-$2-$3-$4"
    /usr/bin/time -f 'wall_seconds=%e peak_rss_kib=%M' -o "$out/$name.rss" \
      "$bindir/magicq_tensor_scale" "$@" >"$out/$name.csv" 2>"$out/$name.err"
    echo "Completed $name"
}
pids=()
for spec in 'dmrg 64 32 8' 'dmrg 48 48 8' 'tebd 256 64 16' 'tdvp 128 32 8' \
            'tebd 128 32 8' 'tebd 512 32 8' 'peps 8 16 1' 'peps 8 32 1' \
            'peps 16 16 1' 'peps 16 32 1' 'peps 32 16 1' 'peps 32 32 1'; do
    run_case $spec &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
