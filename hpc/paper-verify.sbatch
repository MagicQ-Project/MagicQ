#!/bin/bash
#SBATCH --job-name=mq-paper-check
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=mq-paper-%j.out
source hpc/applications-env.sh
build="$SLURM_SUBMIT_DIR/.paper-verify"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" --parallel 4
(cd "$build" && ctest --output-on-failure -j2)
cmake --install "$build" --prefix "$out/install" >/dev/null
cmake -S tests/consumer -B "$build/consumer" -DCMAKE_PREFIX_PATH="$out/install"
cmake --build "$build/consumer" && "$build/consumer/first_magic"
"$build/magicq_onset" > "$out/onset.csv"
echo STUDY_OK
