# Multi-GPU execution

Choose a partition by the calculation you want to repeat. All entry points
below block until completion. The results are host arrays or host MPS objects.
One worker owns a device and a separate stream for the duration of a call.

| Work | Partition | Required input per card |
|---|---|---|
| One exact Pauli transform | Disjoint XOR row intervals | Full state or density |
| Many dense inputs | Contiguous sample intervals | Local samples |
| Ground states and quenches | Independent chains | One chain at a time |
| Lattice parameter scans | Independent periodic cells | One environment at a time |

## One state

```python
import magicq as mq
from magicq import multi_gpu

psi = mq.State.plus(12)
mq.Circuit(12).t(0).apply(psi)
result = multi_gpu.moments(psi)
print(result.sre2)  # 0.4150374993
```

By default each process-visible CUDA device takes one interval. You can pass
`devices=[0, 1]` to use the first two devices. Indices refer to the local
device order after any visibility restrictions. Duplicates, invisible devices
and empty shards are rejected. Selecting one device is supported.

Each worker receives a complex128 copy of the same data. For mask x it reads
paired indices y and y XOR x. No device fetches amplitudes from its peers.
For n qubits, each worker returns two raw arrays of n+1 weight bins.
Weight zero isolates the identity term. The host adds matching bins with
`math.fsum` in device-list order and divides by the Hilbert dimension.
Logarithms and ratios are evaluated only after this sum. Floating-point
reductions within CUDA blocks may vary in the last few bits.
`multi_gpu.fourth_moment(psi)` bypasses the histograms.

A pure vector takes $16\,2^n$ bytes and a dense matrix takes $16\,4^n$
bytes on **each** device. Replication cannot pool GPU memory for a single
input. The default 256 MiB scratch limit is per worker and excludes input,
output, allocator caches, validation and reductions. Physicality is checked
once per replicated state, on the first device. Use `validate=False` only for
trusted, already normalized inputs.

## Independent experiments

```python
import numpy as np
from magicq import gpu_sweeps as tn

angles = np.linspace(0, np.pi / 2, 17)
vectors = np.stack([np.ones_like(angles), np.exp(1j * angles)], axis=1) / np.sqrt(2)
print(multi_gpu.batch_moments(vectors, kind="state").sre2)

initial = mq.MPS.product("01" * 4)
jobs = [(mq.OperatorMPO.xxz(8, delta), initial) for delta in (0.5, 0.8, 1.0)]
grounds = tn.batch_dmrg(jobs, sweeps=5, max_bond=16)
quench = mq.OperatorMPO.xxz(8, 0.25)
runs = tn.batch_tdvp([(quench, g.state) for g in grounds], 0.05, 3)
print([r.energies[-1] for r in runs])
```

For dense mixed states use `kind="density"` and shape (B,d,d).
The scheduler uses at most B GPUs by default. For lattice scans use
`magicq.gpu_ctm.batch_ctmrg(cells, chi=32)`. Each worker runs full solves
serially, so balance the expected computational cost across adjacent inputs.
All results preserve input order. The tensor-network batch calls accept
`backend="rocm"` with a HIP build of CuPy or `backend="numpy"` for serial
reference runs. Dense XOR sharding uses CUDA only.

## Verification

```sh
python benchmarks/verify_accelerator.py cuda12 --devices 2 --network-grad
python benchmarks/gpu_multi.py --require 2 --repeat 5
```

Choose cuda13 for a CUDA 13 environment. The optional network gradient
check also requires PyTorch on each device and compares each derivative
with C++ centered differences. To check the tensor network backends on
two AMD GPUs, use `python benchmarks/verify_accelerator.py rocm --devices 2 --network-grad`.
The dense transform remains CUDA-only. The second command times the
complete synchronous API including host transfers, dispatch and reduction.
Strong-scaling efficiency divides the one-card time by the product of card
count and elapsed time. Use the same model of GPU on all workers. A one-card
run checks unequal partitions and individual kernels but cannot establish
multi-card speedup. See [measurements](../benchmarks/ACCELERATORS.md).

## Independent CUDA workers

Each host holds the same contiguous input. Its worker runs one interval of
XOR rows. A record contains the half-open interval, the dimension, a digest
of the original complex128 array and additive weight bins. Transfer only
these records to the coordinator. The input hash helps detect a mismatch
between workers, it does not authenticate an untrusted worker.

```python
from dataclasses import asdict
import json
from pathlib import Path
from magicq import multi_gpu as mg

def worker(psi, rank, workers):
    shard = mg.moment_shard(psi, rank, workers)
    Path(f"part-{rank}.json").write_text(json.dumps(asdict(shard)))

def reduce_parts(paths):
    records = [mg.MomentShard(**json.loads(Path(p).read_text())) for p in paths]
    return mg.merge_shards(records).sre2
```

The coordinator sorts the intervals, rejects gaps, overlaps and mixed
inputs, sums the raw weights, then normalizes once. It can run on CPU.
For an 18-qubit end-to-end check, run one of the first two commands on
each of two NVIDIA GPUs and copy the records to the same directory.

```sh
python benchmarks/distributed_rows.py --rank 0 --repeat 3 > rank0.json
python benchmarks/distributed_rows.py --rank 1 --repeat 3 > rank1.json
python benchmarks/distributed_rows.py --merge rank0.json rank1.json
```

Rank zero also runs a full single-card calculation. The check requires
distinct device fingerprints and compares every field to this reference.
An overlap of zero is a sequential test. Even a positive clock overlap
alone cannot certify concurrency across machines. Use the single-host
benchmark above to evaluate simultaneous scheduling and speedup.


## Physical device validation

Use the [hardware checks](PHYSICAL_DEVICES.md) to distinguish a local
multi-device run from independent hosts exchanging XOR shards. The
second test verifies the reduction and records both time windows.
It does not split a single DMRG state across GPUs.
