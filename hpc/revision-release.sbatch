#!/bin/bash
#SBATCH --job-name=mq03-release
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
build="$SLURM_SUBMIT_DIR/.release03-build"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DMAGICQ_BENCHMARKS=ON
# Limit concurrent high-memory C++ template compilations.
cmake --build "$build" -j3
(cd "$build" && ctest -j4 --output-on-failure)
cmake --install "$build" --prefix "$build/installed"
cmake -S tests/consumer -B "$build/consumer" -DCMAKE_PREFIX_PATH="$build/installed"
cmake --build "$build/consumer"
"$build/consumer/first_magic"
"$build/magicq_lesson_filtered_witness"
"$build/magicq_lesson_xor_trace"
# Representative published truncations, regenerated with the final public library.
bash applications/run_extensions.sh "$build" "$out/tn" 8 tn
bash applications/run_extensions.sh "$build" "$out/shallow" 8 shallow
"$build/magicq_classics" bell > "$out/bell.csv"
"$build/magicq_noisy_witness" 4 120 .002 14701 ring > "$out/noisy-check.csv"
module load amd/Anaconda/2023.3
wheel="$SLURM_SUBMIT_DIR/benchmark-support/qiskit_aer-0.17.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
echo "32b2b056b1132f21af3ec76ec4de19b1b1871aa842a8fa3f01617a88f929365c  $wheel" | sha256sum -c -
aer="$build/aer-python"
mkdir -p "$aer"
# An official wheel is a zip archive. Loading from a per-project directory also
# works on cluster Python installations without pip, and leaves shared modules intact.
python -m zipfile -e "$wheel" "$aer"
export PYTHONPATH="$aer:$SLURM_SUBMIT_DIR/.cpu03-python/site"
python -c 'import qiskit, qiskit_aer, numpy; print(qiskit.__version__, qiskit_aer.__version__, numpy.__version__)'
srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python benchmarks/run_mps.py \
    "$build/magicq_mps_bench" "$out/mps" --label AMD_EPYC_7H12
echo RELEASE_OK
