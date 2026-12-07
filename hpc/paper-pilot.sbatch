#!/bin/bash
#SBATCH --job-name=mq-paper-pilot
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=mq-paper-%j.out
source hpc/applications-env.sh
cmake -S . -B "$bindir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$bindir" --target magicq_mpemba magicq_ising magicq_diffusion -j4
time "$bindir/magicq_mpemba" 48 1.5 4 18 731 > "$out/mpemba.csv"
time "$bindir/magicq_ising" 20 1 30000 341 > "$out/ising.csv"
time "$bindir/magicq_diffusion" 10 80 4100 > "$out/diffusion.csv"
echo PILOT_OK
