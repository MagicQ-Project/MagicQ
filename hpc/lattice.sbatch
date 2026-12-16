#!/bin/bash
#SBATCH --job-name=mq-lattice
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:12:00
source hpc/applications-env.sh
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_lattice -j5
pids=()
for spec in '0 8 200' '0 16 200' '0 32 200' '0 64 200' '64 2 16' '32 3 8' '16 4 8' '16 3 8'; do
  name=${spec// /-}
  /usr/bin/time -f 'wall_seconds=%e peak_rss_kib=%M' -o "$out/$name.rss" "$bindir/magicq_lattice" $spec > "$out/$name.csv" &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"
