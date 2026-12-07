#!/bin/bash
#SBATCH --job-name=mq03-manual-verify
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:15:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
build="$SLURM_SUBMIT_DIR/.release03-build"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DMAGICQ_BENCHMARKS=ON
cmake --build "$build" -j2
(cd "$build" && ctest -j3 --output-on-failure)
cmake --install "$build" --prefix "$build/installed-article"
cmake -S tests/consumer -B "$build/consumer-article" -DCMAKE_PREFIX_PATH="$build/installed-article"
cmake --build "$build/consumer-article"
"$build/consumer-article/first_magic"
"$build/magicq_lesson_entanglement"
"$build/magicq_lesson_sampled_witness"
module load amd/Anaconda/2023.3
export PYTHONPATH="$build/aer-python:$SLURM_SUBMIT_DIR/.cpu03-python/site"
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python benchmarks/run_mps.py \
    "$build/magicq_mps_bench" "$out/mps" --label AMD_EPYC_7H12
echo ARTICLE_INTERFACE_OK
