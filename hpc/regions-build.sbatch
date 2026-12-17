#!/bin/bash
#SBATCH --job-name=mq08pilot
#SBATCH --partition=q_amd_share
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:10:00
#SBATCH --output=build-%j.log
source hpc/applications-env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMAGICQ_TESTS=OFF -DMAGICQ_EXAMPLES=OFF -DMAGICQ_APPLICATIONS=OFF -DMAGICQ_BENCHMARKS=ON
cmake --build build --target magicq_scalar_bench -j4
cat >smoke.cpp <<'CPP'
#include <magicq/magicq.hpp>
#include <iostream>
using namespace magicq;
int main(){
    auto psi = State::plus(10);
    auto all = subsystem_moments(psi,4);
    auto rho = MPO::pure(MPS::product("0000000000"));
    auto rows = rho.interval_moments(8);
    std::cout<<all.size()<<" "<<rows.size()<<" "<<rows.back().fourth_moment<<"\n";
    return all.size()!=1024 || rows.size()!=52 || std::abs(rows.back().fourth_moment-1)>1.e-9;
}
CPP
g++ -std=c++17 -Iinclude smoke.cpp -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o smoke
./smoke
g++ -O3 -std=c++17 -Iinclude -Isrc benchmarks/regions_dense.cpp -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o bench
./bench state 7 916 1 4 > "$out/dense.csv"
./bench rank2 9 918 1 4 >> "$out/dense.csv"
cat "$out/dense.csv"
g++ -O3 -std=c++17 -Iinclude benchmarks/regions_chain.cpp -Lbuild -lmagicq -Wl,-rpath,"$PWD/build" -pthread -o chain
./chain 32 6 3 42 1 3 > "$out/chain.csv"
cat "$out/chain.csv"
echo PILOT_OK
