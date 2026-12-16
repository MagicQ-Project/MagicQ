#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
stage=$(mktemp -d /tmp/mqepyc-XXXXXXXX)
cd "$root"
mkdir -p "$stage"/{src/{magic,core,parallel},results}
cp -R include "$stage/"
cp src/core/{detail,views}.hpp "$stage/src/core/"
cp src/magic/{moments.cpp,fourth_kernel.hpp,fourth_tuning.hpp,pauli_transform.hpp} "$stage/src/magic/"
cp src/parallel/workers.* "$stage/src/parallel/"
cp benchmarks/epyc_accelerated/{moments.cpp,run.sh,*.sbatch} "$stage/"
echo "$stage"
