# Sourced from an allocation in the MagicQ project after applications-env.sh.
# Install the official Julia runtime and a hash-verified offline mirror locally
# in the project so compute nodes never download packages or modify user depots.
module load amd/Anaconda/2023.3
project_root="$SLURM_SUBMIT_DIR"
runtime="$project_root/.hadamag03"
rev=68309e74b567c0ee71b80655153c09121c6dfd4e
export JULIA_PKG_OFFLINE=true JULIA_PKG_SERVER=""
export JULIA_NUM_PRECOMPILE_TASKS=2
if [[ -n "${MAGICQ_HADAMAG_PROJECT:-}" ]]; then
    # A site may already have the pinned upstream checkout and an instantiated
    # Julia depot. This path does not require the campaign-specific air-gap files.
    hada_project="$MAGICQ_HADAMAG_PROJECT"
    julia_bin="${MAGICQ_JULIA:-julia}"
else
    hada_project="$runtime/HadaMAG"
    julia_bin="$runtime/julia-1.12.4/bin/julia"
    export JULIA_DEPOT_PATH="$runtime/depot"
    if [[ ! -f "$runtime/.inputs-verified" ]]; then
        cd "$project_root"
        if [[ ! -f hadamag-assets.sha256 ]]; then
            echo "Set MAGICQ_HADAMAG_PROJECT to an instantiated HadaMAG checkout and MAGICQ_JULIA to Julia 1.12.4." >&2
            exit 1
        fi
        sha256sum -c hadamag-assets.sha256
        mkdir -p "$runtime"
        tar -xzf julia-1.12.4-linux-x86_64.tar.gz -C "$runtime"
        tar -xzf hadamag-depot03.tar.gz -C "$runtime"
        touch "$runtime/.inputs-verified"
    fi
fi
expected=$(sha256sum "$project_root/benchmarks/hadamag-manifest.toml" | cut -d' ' -f1)
actual=$(sha256sum "$hada_project/Manifest.toml" | cut -d' ' -f1)
[[ "$expected" = "$actual" ]] || { echo "HadaMAG manifest differs from the measured environment" >&2; exit 1; }
"$julia_bin" --version
build="$project_root/.release03-build"
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DMAGICQ_BENCHMARKS=ON
cmake --build "$build" --target magicq_scalar_bench -j2
run_hadamag() {
    srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores python benchmarks/compare_hadamag.py \
        "$build/magicq_scalar_bench" "$hada_project" "$out/measurements" \
        --julia "$julia_bin" --upstream-revision "$rev" "$@"
}
