# Sourced inside an allocated Slurm job.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load amd/gcc_compiler/13.2.0
if ! cmake --version 2>/dev/null | awk 'NR==1{split($3,v,".");ok=(v[1]>3||v[1]==3&&v[2]>=15)}END{exit !ok}'; then
    cm=$(module -t avail 2>&1 | sed -E 's/\(default\)|\(D\)//g' | tr ' ' '\n' | grep -Ei '(^|/)cmake/[0-9]+' | sort -Vr | head -1)
    module load "$cm"
fi
export CXX="$(command -v g++)" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export bindir="$SLURM_SUBMIT_DIR/.applications-build"
export out="$SLURM_SUBMIT_DIR/results/$SLURM_JOB_ID"
mkdir -p "$out"
exec > >(tee "$out/run.log") 2>&1
echo "Slurm $SLURM_JOB_ID on $(hostname), cores $SLURM_CPUS_PER_TASK"
"$CXX" --version | head -1
lscpu | grep -E 'Model name|Architecture' || true
