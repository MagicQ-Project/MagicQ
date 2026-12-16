# Physical GPU checks

Run the commands from the repository root with the installed MagicQ build.
Save the JSON output together with the commit ID. All compute commands
require hardware. Only the merge step can run on a CPU without CuPy.

## One machine

Use a matching CUDA build of CuPy and a working `nvidia-smi` for NVIDIA.
The experimental AMD path needs HIP CuPy with double-precision linear
algebra. Choose the command matching the machine.

```sh
python benchmarks/physical_devices.py local --backend cuda --devices 1
python benchmarks/physical_devices.py local --backend cuda --devices 2
python benchmarks/physical_devices.py local --backend rocm --devices 1
python benchmarks/physical_devices.py local --backend rocm --devices 2
```

The driver selects the first requested number of visible devices. It
rejects a backend mismatch, too few devices and duplicate PCI addresses.
On NVIDIA it also requires distinct hashes of the physical GPU UUIDs.
The AMD identity check uses local PCI addresses. On a partitioned system,
check the physical topology before counting accelerator boards.

Each worker enters its assigned CuPy device and stream, synchronizes,
then waits at a thread barrier. It runs four two-site DMRG sweeps on
an eight-site open XXZ chain. Even ranks use anisotropy 0.5 and odd ranks
use 1.25. Every returned MPS tensor must be a complex128 array resident on
the expected device. On the CPU the driver diagonalizes the dense Hamiltonian,
checks the energy within $10^{-9}$ and requires
$\|H\psi-E_0\psi\|_2<10^{-8}$ for the normalized result.
It repeats the calculation through `batch_dmrg` with complex arithmetic
and checks the returned energies in input order. On CUDA it also compares
every field of a 12-qubit sharded Pauli transform with C++.

The command checks device routing and accuracy. Stream times include
startup, host dispatch and solver synchronizations. Use
[the scaling benchmark](MULTI_GPU.md#verification) for timing comparisons.
Each DMRG problem fits on one device. For a separate check of gradients
and real-time evolution, run `benchmarks/verify_accelerator.py` with
`--network-grad` and the matching PyTorch build.

## Two CUDA hosts

When two independent GPU runtimes are available, divide one exact
Pauli transform across their first visible GPUs. Install the same
MagicQ build on both. Keep both clocks synchronized. On one host,
generate a single Unix timestamp about two minutes ahead.

```sh
python -c 'import time; print(int(time.time()) + 120)'
```

Replace `START` with the same integer on both hosts. Start the first
command on host A and the second on host B before that time.

```sh
python benchmarks/physical_devices.py worker --rank 0 --start START > rank0.json
python benchmarks/physical_devices.py worker --rank 1 --start START > rank1.json
```

Each worker first checks DMRG and warms its shard kernel. If either
misses the scheduled start, choose a fresh timestamp and rerun both.
The default job uses 18 qubits and repeats each half of the transform
for at least 12 seconds. Set `--qubits 16` or change `--seconds` on
both hosts to adjust the cost. Each repetition ends with a synchronized
CUDA event. After the timed interval, rank zero also evaluates the full
transform. Copy the two JSON files into one directory and run

```sh
python benchmarks/physical_devices.py merge rank0.json rank1.json
```

The check requires two distinct hashes of NVIDIA GPU UUIDs, one schedule,
a start delay of at most one second, and at least 80% of the requested
duration in both host-clock overlap and per-worker stream intervals.
The last two disjoint XOR shards must cover the same input in full.
The reducer checks their digest, combines unnormalized bins, then
compares every output with the full result to within $10^{-10}$.

The overlap is an estimate from the two host clocks. CUDA events time
each device's stream independently and can include idle intervals.
This experiment verifies a distributed result on distinct GPUs.
It cannot establish simultaneous kernel occupancy, single-host
multi-GPU scaling or the speed of interconnect transfers. The JSON
records are intended for trusted collaborators.
