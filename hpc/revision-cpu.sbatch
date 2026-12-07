#!/bin/bash
#SBATCH --job-name=mq03-cpu
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
# Keep the science production binaries intact while other jobs are running.
build="$SLURM_SUBMIT_DIR/.cpu03-build"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build" -j4
(cd "$build" && ctest -j2 --output-on-failure)
cmake --install "$build" --prefix "$build/installed"
cmake -S tests/consumer -B "$build/consumer" -DCMAKE_PREFIX_PATH="$build/installed"
cmake --build "$build/consumer" -j2
"$build/consumer/first_magic"
module load amd/Anaconda/2023.3
package="$SLURM_SUBMIT_DIR/benchmark-support/amd-python-wheels.tar"
private="$SLURM_SUBMIT_DIR/.cpu03-python"
mkdir -p "$private"
echo "dc591fed9d2a47f8d4e538012cf85141a68d9541959b5ad0e08df8542f4bc113  $package" | sha256sum -c -
tar -xf "$package" -C "$private"
if python -m pip --version >/dev/null 2>&1; then
    python -m pip install --disable-pip-version-check --no-index --no-cache-dir --no-deps \
        --upgrade --target "$private/site" "$private"/wheels/*.whl
else
    # These pinned wheels carry importable packages and native libraries at
    # their wheel roots. No console entry points are needed by the benchmark.
    python - "$private" <<'PY'
from pathlib import Path
from zipfile import ZipFile
import sys
base=Path(sys.argv[1])
for wheel in sorted((base/"wheels").glob("*.whl")):
    with ZipFile(wheel) as z: z.extractall(base/"site")
PY
fi
export PYTHONPATH="$private/site"
python -c 'import numpy, scipy, qiskit; print(numpy.__version__,scipy.__version__,qiskit.__version__)'
for suite in smoke external ablation; do
    srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores python benchmarks/run_scalar.py \
        "$build/magicq_scalar_bench" "$out/$suite" "$suite" --label AMD_EPYC_7H12
done
echo STUDY_OK
