#!/bin/bash
#SBATCH --job-name=mq-measure
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
source hpc/applications-env.sh
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_lattice magicq_charge magicq_charge_grid_tests magicq_grid_tests -j4
"$bindir/magicq_charge_grid_tests"
"$bindir/magicq_grid_tests"
/usr/bin/time -f "%e %M" -o "$out/stress.rss" "$bindir/magicq_charge" 48 56 512 0 >"$out/stress.csv" & a=$!
"$bindir/magicq_lattice" 16 4 8 >"$out/grid.csv" & b=$!
"$bindir/magicq_lattice" 32 3 8 >"$out/grid32.csv" & c=$!
"$bindir/magicq_lattice" 64 2 16 >"$out/grid64.csv" & d=$!
fail=0
for pid in $a $b $c $d;do wait "$pid" || fail=1;done
exit "$fail"
