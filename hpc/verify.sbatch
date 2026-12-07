#!/bin/bash
#SBATCH --job-name=magicq-v0
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=magicq-%j.out
#SBATCH --error=magicq-%j.err
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
out="results/$SLURM_JOB_ID"
mkdir -p "$out"
exec > >(tee "$out/verification.log") 2>&1
if ! type module >/dev/null 2>&1 && test -r /etc/profile.d/modules.sh; then source /etc/profile.d/modules.sh; fi
if ! type module >/dev/null 2>&1 && test -r /usr/share/Modules/init/bash; then source /usr/share/Modules/init/bash; fi
module_names() { module -t avail 2>&1 | sed -E 's/\(default\)|\(D\)//g' | tr ' ' '\n' | grep -Ei "$1" | sort -Vr || true; }
compatible() { test "$(g++ -dumpfullversion -dumpversion 2>/dev/null | cut -d. -f1)" -ge 9 2>/dev/null; }
if ! compatible && type module >/dev/null 2>&1; then
    for mod in amd/gcc_compiler/13.2.0 $(module_names '(^|/)gcc(_compiler)?/[0-9]+'); do
        if module load "$mod" && compatible; then break; fi
    done
fi
if ! compatible; then echo "A GCC 9+ module is required. Available compilers:"; module_names 'gcc|gnu|devtool'; exit 2; fi
cmake_ok() { cmake --version 2>/dev/null | awk 'NR==1{split($3,v,"."); if(v[1]>3 || (v[1]==3 && v[2]>=15)) ok=1}END{exit !ok}'; }
if ! cmake_ok && type module >/dev/null 2>&1; then
    for mod in $(module_names '(^|/)cmake/[0-9]+'); do if module load "$mod" && cmake_ok; then break; fi; done
fi
export CXX="$(command -v g++)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -u
echo "Job $SLURM_JOB_ID, $SLURM_CPUS_PER_TASK allocated cores"
lscpu | grep -Ei 'Model name|Architecture|CPU MHz' || true
"$CXX" --version
build="$SLURM_SUBMIT_DIR/.magicq-hpc-build"
mkdir -p "$build"
if cmake_ok; then
    cmake --version
    cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DMAGICQ_EXAMPLES=ON -DMAGICQ_BENCHMARKS=ON
    cmake --build "$build" --parallel "$SLURM_CPUS_PER_TASK"
    (cd "$build" && ctest --output-on-failure)
else
    echo "Using the offline C++17 build (no recent CMake module)"
    flags=(-std=c++17 -O3 -pthread -DNDEBUG -Iinclude -Isrc -Ithird_party/eigen)
    objects=()
    for src in src/*/*.cpp; do
        name=${src#src/}
        obj="$build/${name/\//_}.o"
        "$CXX" "${flags[@]}" -c "$src" -o "$obj"
        objects+=("$obj")
    done
    ar rcs "$build/libmagicq.a" "${objects[@]}"
    for src in tests/test_magicq.cpp benchmarks/kernels.cpp benchmarks/networks.cpp examples/*.cpp; do
        bin="$build/magicq_$(basename "$src" .cpp)"
        "$CXX" "${flags[@]}" "$src" "$build/libmagicq.a" -o "$bin"
        if [[ $src == examples/* ]]; then "$bin" > "$out/$(basename "$bin").txt"; fi
    done
    for suite in states pure mixed tensors sampling dynamics optimization variational review interface; do "$build/magicq_test_magicq" "$suite"; done
fi
for run in pure:8 pure:10 pure:12 mixed:8 mixed:10; do
    repr=${run%:*}; n=${run#*:}
    "$build/magicq_kernels" "$repr" "$n" 7 "$SLURM_CPUS_PER_TASK" > "$out/${repr}_${n}.csv"
done
"$build/magicq_encoded_magic" > "$out/encoded_magic.csv"
"$build/magicq_quench" > "$out/quench.csv"
if test -x "$build/magicq_network_bench"; then "$build/magicq_network_bench" > "$out/networks.csv"; else "$build/magicq_networks" > "$out/networks.csv"; fi
echo "MagicQ validation, five dense cases and the long-chain benchmark passed."
