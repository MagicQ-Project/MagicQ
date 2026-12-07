#!/bin/bash
#SBATCH --job-name=mq03-reader-controls
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:08:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
build="$SLURM_SUBMIT_DIR/.release03-build"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j3
(cd "$build" && ctest -j4 --output-on-failure)
cmake --install "$build" --prefix "$build/installed-controls"
cmake -S tests/consumer -B "$build/consumer-controls" -DCMAKE_PREFIX_PATH="$build/installed-controls"
cmake --build "$build/consumer-controls"
"$build/consumer-controls/first_magic"
"$build/magicq_lesson_mixed_bell" > "$out/mixed-bell.txt"
"$build/magicq_tn_control" phase 60 7 10000 21033 > "$out/binomial128.csv" &
phase_pid=$!
"$build/magicq_tn_control" ising 14 0.1 32 1e-12 9401 > "$out/ising-01.csv" &
ordered_pid=$!
"$build/magicq_tn_control" ising 14 1 32 1e-12 9410 > "$out/ising-10.csv" &
critical_pid=$!
wait "$phase_pid"
wait "$ordered_pid"
wait "$critical_pid"
echo READER_CONTROLS_OK
