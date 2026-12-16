# Experimental GPU evolution

These examples need CuPy and an NVIDIA GPU. They use complex double
precision and leave results on the current device. Keep the same device
and stream throughout an experiment. The first call may compile kernels.

## A noisy circuit

Begin with two qubits in the zero state. Apply a Hadamard gate and a T
gate in the first layer, then a controlled NOT in the second. Each
layer ends with independent local depolarization of **both** qubits.

```python
import magicq as mq
from magicq import gpu
from magicq.gpu_evolution import noisy_layers

layers = [mq.Circuit(2).h(0).t(0), mq.Circuit(2).cnot(0, 1)]
psi = mq.State.zero(2).amplitudes()
rho = noisy_layers(psi, layers, [0., 0.05, 0.2, 1.])
print(gpu.moments(rho, kind="density").witness2.get())
```

At zero noise the witness is about 0.4150375. At full depolarization it
is −4. A positive value certifies magic. A nonpositive value alone cannot
determine whether the state is a mixture of stabilizer states.

For each site, the channel retains a fraction `1 - p` of the input
and replaces that site by the maximally mixed qubit with probability
`p`. The discarded qubit is traced out. A scalar probability produces
a single matrix. A vector runs one independent experiment per probability,
using that probability at every site after every layer. This differs
from applying one final channel to a noiseless circuit.

Pass a normalized vector or a positive, unit-trace density matrix.
The routine checks physical validity by default. Only use `validate=False`
for trusted input. It skips even the density matrix eigenvalue test.
For a batch of B experiments on n sites, the output alone requires
`16 * B * 4**n` bytes. The default `max_bytes` limits that output to
512 MiB. Allow extra memory for the input, validation and measurements.
Split the probability vector into smaller batches when needed.

## A local measurement on a spin chain

```python
from magicq import gpu
from magicq.gpu_evolution import GpuMPS

state = GpuMPS.product("01" * 16)
state.tebd_xxz(dt=0.12, steps=4, delta=0.7, max_bond=64, cutoff=1e-12)
rho = state.reduced([15, 16, 17])
print(float(gpu.moments(rho).witness2))
print(state.largest_bond, state.discarded_weight_sum)
```

The leftmost character specifies site zero. The first index passed to
`reduced` becomes the least significant bit in its output. An existing
CPU chain can be imported as `GpuMPS(cpu_state.tensors())`. Call
`state.to_cpu()` to recover a CPU MPS without expanding the full state.

Both `tebd_xxz` and `apply_pair(i, U)` modify the GPU object in place.
For a 4 by 4 unitary on sites i and i+1, site i is the low bit of the
gate matrix. TEBD uses the same open-chain Strang splitting and local
truncation order as the CPU implementation. Orthogonality is maintained
by QR and the two-site split uses a full singular value decomposition.
Singular values transfer to the host to select an adaptive rank. Small
bonds can therefore run faster on the CPU.

A cutoff controls the discarded fraction of squared singular values.
A hard bond cap may discard more. The accumulated loss is a diagnostic,
not a rigorous error estimate. Recalculate at the same physical time with
half the step size, larger bonds and a tighter cutoff before interpreting
a crossing or threshold.

## Reproduce the benchmarks

Run these commands in the repository with an installed CPU package,
CuPy and, for the second command, PyTorch with CUDA support.

```bash
python benchmarks/gpu_evolution.py --n 12 --batch 2 --depth 4 --repeats 10
python benchmarks/torch_evolution.py --n 12 --batch 2 --depth 4 --repeats 10
```

The first benchmark compares the same circuit against an independent
CuPy tensor implementation and checks the 32-site chain against MagicQ
on CPU. The second uses eager PyTorch local matrix multiplications and
partial traces. Both measure complete circuit evolution, including
validation, allocation and synchronization with the input vector already
on the GPU. Measurement time is separate. The PyTorch timing interval
uses the bootstrap median of paired time ratios. These tests do not
establish speedups for compiled PyTorch, other simulators or MPS evolution.
