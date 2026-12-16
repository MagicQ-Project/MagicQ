#!/bin/bash
#SBATCH --job-name=mq-tn-scale
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:15:00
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
for spec in 'peps 64 16 1' 'peps 64 24 1' 'tebd 1024 64 16' 'tebd 256 64 32' \
            'tebd 256 32 32' 'tdvp 512 32 8' 'tdvp 128 32 16' 'dmrg 96 32 8'; do
    run_case $spec &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
