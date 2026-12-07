#!/bin/bash
#SBATCH --job-name=mq03-pilot
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_mps_magic magicq_mpemba magicq_diffusion magicq_ising magicq_model_tests -j4
"$bindir/magicq_model_tests" replicas
"$bindir/magicq_model_tests" estimators
time "$bindir/magicq_mps_magic" phase 60 .25 500 64 1e-14 9029 > "$out/phase60.csv" &
time "$bindir/magicq_mps_magic" ising 14 1 500 32 1e-12 9029 > "$out/ground14.csv" &
time "$bindir/magicq_mpemba" 52 1.5 6 96 731 1e-14 > "$out/li52.csv" &
time "$bindir/magicq_ising" 28 1 100000 9300 > "$out/ising28.csv" &
pids=$(jobs -p)
for pid in $pids; do wait "$pid"; done
test "$(wc -l < "$out/phase60.csv")" -eq 2
test "$(wc -l < "$out/ground14.csv")" -eq 2
test "$(wc -l < "$out/ising28.csv")" -eq 2
test "$(wc -l < "$out/li52.csv")" -eq 64
echo PILOT_OK
