#!/bin/bash
#SBATCH --job-name=mq03-cpc-layouts
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:10:00
#SBATCH --output=mq03-%j.out
source hpc/applications-env.sh
module load amd/Anaconda/2023.3
build="$SLURM_SUBMIT_DIR/.release03-build"
cmake --build "$build" --target magicq_mps_magic magicq_noisy_witness -j2
python applications/plots/referee_controls.py "$build" "$out/pilot" --pilot --workers 4
python applications/plots/referee_controls.py "$build" "$out/physics" --workers "$SLURM_CPUS_PER_TASK"
(cd "$build" && ctest -j4 --output-on-failure)
echo REFEREE_PHYSICS_OK
