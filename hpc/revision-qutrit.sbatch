#!/bin/bash
#SBATCH --job-name=mq03-qutrit-release
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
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
"$build/magicq_lesson_qutrit_mana" > "$out/qutrit-example.txt"
"$build/magicq_lesson_mixed_bell" > "$out/bell-example.txt"
"$build/magicq_qutrit_bench" 6 7 > "$out/qutrit.csv"
module -t avail 2>&1 | grep -i julia | head -10 > "$out/julia-modules.txt" || true
echo QUTRIT_RELEASE_OK
