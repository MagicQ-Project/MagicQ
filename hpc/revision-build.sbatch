#!/bin/bash
#SBATCH --job-name=mq03-build
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_mps_magic magicq_mpemba magicq_diffusion magicq_ising magicq_shallow_magic -j4
time "$bindir/magicq_shallow_magic" 8 4100 > "$out/shallow.csv"
time "$bindir/magicq_diffusion" 24 32 4100 probe-open > "$out/n24-probe.csv"
if module load amd/Anaconda/2023.3; then
    python -c 'import platform,importlib.util; print(platform.python_version(),platform.machine()); print({k:bool(importlib.util.find_spec(k)) for k in ("numpy","scipy","qiskit","rustworkx","dill","stevedore","threadpoolctl")})' || true
fi
echo BUILD_OK
