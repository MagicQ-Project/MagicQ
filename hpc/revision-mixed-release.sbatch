#!/bin/bash
#SBATCH --job-name=mq03-mixed-verify
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
module load amd/Anaconda/2023.3
build="$SLURM_SUBMIT_DIR/.release03-build"
old="$build/installed"
if [ -f "$old/lib64/libmagicq.so" ]; then lib="$old/lib64"; else lib="$old/lib"; fi
# This install was produced by revision-release.sbatch before the replica-kernel changes.
"$CXX" -O3 -std=c++17 -I"$old/include" benchmarks/mixed_prefix.cpp -L"$lib" -lmagicq -Wl,-rpath,"$lib" -o "$build/prior_prefix_bench"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python benchmarks/run_prefix.py \
    "$build/prior_prefix_bench" "$out/prefix-before.csv" --machine AMD_EPYC_7H12 --stage ordered_loops
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DMAGICQ_BENCHMARKS=ON
cmake --build "$build" -j3
(cd "$build" && ctest -j4 --output-on-failure)
cmake --install "$build" --prefix "$build/installed-final"
cmake -S tests/consumer -B "$build/consumer-final" -DCMAKE_PREFIX_PATH="$build/installed-final"
cmake --build "$build/consumer-final"
"$build/consumer-final/first_magic"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python benchmarks/run_prefix.py \
    "$build/magicq_mixed_prefix_bench" "$out/prefix-final.csv" --machine AMD_EPYC_7H12 --stage fused_gemm
"$build/magicq_lesson_sampled_witness"
"$build/magicq_mixed_prefix" 80 1 7 1e-14 80 replica 6000000 > "$out/critical-80-7.csv"
"$build/magicq_mixed_prefix" 80 1 10 1e-14 12 sample 4096 15931 > "$out/draw-80-10-12-15931.csv"
bash applications/run_extensions.sh "$build" "$out/replica" 8 replica
bash applications/run_extensions.sh "$build" "$out/shallow" 8 shallow
echo MIXED_RELEASE_OK
