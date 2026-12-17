Accelerated measurements
========================

Install the package following :doc:`install`. Select one CuPy build for
your installed NVIDIA driver and CUDA toolkit. The first CUDA call
compiles the selected kernel. For measured workloads see :doc:`benchmarks`.

One transform for a noise scan
------------------------------

.. code-block:: python

   import magicq as mq
   import numpy as np

   psi = mq.State.plus(1)
   mq.Circuit(1).t(0).apply(psi)
   curve = mq.noise_scan(psi, np.linspace(0, 1, 101))
   print(curve.backend, curve.witness2[20])  # cpu, about -0.127706

A negative value is inconclusive. See the robustness example in the quickstart.
Each site is independently depolarized once after preparation. Each coefficient
of weight w acquires the factor (1-p) to the power w. Grouping the second and
fourth moments by weight lets all 101 points share one Pauli transform.
For interleaved noise, evolve each layer explicitly.

External arrays
---------------

Pass one aligned, C-contiguous complex128 NumPy vector or matrix to
``mq.measure``. Use ``mq.batch_moments(a, kind="state")`` for rows of
vectors or ``kind="density"`` for stacked density matrices on CPU.

.. code-block:: python

   import cupy as cp
   from magicq import gpu
   from magicq.gpu_evolution import noisy_layers

   data = cp.asarray(psi.amplitudes())
   print(float(gpu.sre2(data)))
   layers = [mq.Circuit(1).h(0), mq.Circuit(1).t(0)]
   rho = noisy_layers(data, layers, [0.01, 0.05, 0.1])
   print(gpu.moments(rho, kind="density").witness2.get())

``measure`` follows the input device. Explicit ``device="cuda"`` can
upload CPU data. Use CuPy, detached PyTorch CUDA or x64 JAX CUDA arrays
on the current device. Keep DLPack inputs alive and unchanged until the
stream completes. The CuPy fast path returns device arrays. Use the PyTorch path below for gradients.

Exact work is exponential. The layout permits 1 to 22 qubits. We tested
pure inputs through 18. A 14-qubit density alone needs 4 GiB. Positivity
testing costs cubic time in matrix dimension. Reserve ``validate=False``
for trusted inputs. The default 256 MiB scratch budget excludes inputs,
outputs, validation, allocator caches and library workspaces.

For long chains, ``magicq.gpu_evolution.GpuMPS`` supports open XXZ TEBD,
two-site gates and reduced states. CPU can win for small bond dimensions.
For GPU ground states and quenches see the chain example below. TeNPy import and
CPU checkpoints live in ``magicq.workflows``. The repository includes
``docs/GPU_EVOLUTION.md`` and ``docs/WORKFLOWS.md``.

Choose the return value
-----------------------

For a single pure state on CUDA, use ``gpu.sre2(data)`` to return only one
number. Use ``gpu.fourth_moment(data)`` for the normalized fourth moment.
Use ``mq.measure(data)`` when you need both moments at each Pauli weight
or plan to scan noise. A scan reuses these coefficients because a Pauli
string of weight :math:`w` acquires the factor :math:`(1-p)^w`. This
shortcut requires the same channel strength at every site.

.. code-block:: python

   inputs = cp.stack([data, data.conj()])
   results = gpu.moments(inputs, kind="state")
   print(results.sre2.get())

Pass ``kind="density"`` for a batch shaped ``(B,d,d)``. A single square
array with no ``kind`` is a density matrix. A positive ``witness2``
certifies magic. Zero or a negative value is inconclusive. See the
:doc:`full Python reference <../api/python>`.

Framework exchange
------------------

With PyTorch, pass a detached contiguous CUDA tensor and move the
result back with DLPack. On a non-default stream, select the same
stream in CuPy. The example uses CuPy 14.

.. code-block:: python

   import torch

   x = torch.as_tensor(psi.amplitudes(), device="cuda").detach()
   with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
       entropy = torch.from_dlpack(mq.measure(x).sre2)
   print(entropy.item())

With JAX, enable x64 before creating the input. This code executes
eagerly outside of JIT and gradient transformations.

.. code-block:: python

   import jax

   jax.config.update("jax_enable_x64", True)
   x = jax.device_put(psi.amplitudes(), jax.devices("gpu")[0])
   entropy = jax.dlpack.from_dlpack(mq.measure(x).sre2)
   print(float(entropy))

For TensorFlow, explicitly bridge through a single-use DLPack capsule
and keep the input alive. Synchronize before returning a capsule to
the consumer. Run each framework in its own process when testing to
avoid competing GPU memory pools.

.. code-block:: python

   import tensorflow as tf

   with tf.device("/GPU:0"):
       x = tf.constant(psi.amplitudes())
       view = cp.from_dlpack(tf.experimental.dlpack.to_dlpack(x))
       entropy = mq.measure(view).sre2
       cp.cuda.get_current_stream().synchronize()
       print(tf.experimental.dlpack.from_dlpack(entropy.__dlpack__()).numpy())

Open-chain dynamics
-------------------

The ground-state energy for eight spins is approximately −3.37493260.
After changing the anisotropy, monitor the energy of the new Hamiltonian.
Only a four-by-four reduced density enters the witness.

.. code-block:: python

   import magicq as mq
   from magicq import gpu_sweeps as tn

   h = mq.OperatorMPO.xxz(8)
   ground = tn.dmrg(h, mq.MPS.product("01" * 4), sweeps=5, max_bond=16)
   print(ground.sweep_energies[-1], ground.sweep_converged)
   quench = mq.OperatorMPO.xxz(8, delta=0.5)
   run = tn.tdvp(quench, ground.state, dt=0.05, steps=4, max_bond=16)
   print(run.energies, run.discarded_weight_sum)
   print(float(mq.measure(run.state.reduced([3, 4])).witness2))

The two-site sweeps use CUDA by default. For a reference calculation
pass ``backend="numpy"`` to both calls. On a HIP build of CuPy use
``backend="rocm"`` and transfer the final MPS with ``to_cpu()`` before
calling the CPU measurement. Check local residuals and discarded weight,
then repeat at a larger bond cap and smaller time step.

Periodic lattices
-----------------

A two-site product cell gives an exact check. Its two densities have opposite
phase. The single-site witness and the pure-state entropy both equal
:math:`\log_2(4/3)`. For entangled cells compare several environment ranks
and inspect the reported residual and truncation gap.

.. code-block:: python

   import numpy as np
   from magicq import gpu_ctm, multi_gpu

   v = np.array([1.0, np.exp(0.25j * np.pi)]) / np.sqrt(2)
   site = v.reshape(1, 1, 1, 1, 2)
   cell = mq.UnitCellIPEPS(1, 2, [site, site.conj()])
   env = gpu_ctm.ctmrg(cell, chi=4, iterations=12)
   print(env.converged, env.residual)
   print(float(mq.measure(env.density(0, 0)).witness2))
   print(multi_gpu.moments(v).sre2)

With multiple NVIDIA devices the last line partitions the XOR rows.
Each card needs the entire input. Independent batches instead use
``multi_gpu.batch_moments`` or ``gpu_ctm.batch_ctmrg``. Both return
host arrays in the original order.

Differentiable observables
--------------------------

Install PyTorch for your device. Pass a trainable tensor directly to
``measure``. For a detached input choose ``device="torch"`` to keep
the result in PyTorch. A ROCm build uses the PyTorch device name
``cuda``. On Metal use float32 or complex64 and disable CPU fallback.

.. code-block:: python

   import torch
   import magicq as mq

   device = "cuda"  # "mps" on Apple Silicon, "cpu" for a reference run
   angle = torch.tensor(0.37, device=device, requires_grad=True)
   state = torch.stack([angle.cos(), angle.sin()])
   entropy = mq.measure(state).sre2
   entropy.backward()
   print(entropy.item(), angle.grad.item())

For trainable gates or channel parameters see ``magicq.torch``. Use
``magicq.torch_mps.reduced`` to differentiate through a local density
on a chain. CuPy solvers and multi-device scheduling do not record gradients.

Gradients through a quench
--------------------------

The first parameter prepares a ground state. The second controls its
time evolution. The third sets the duration of each of two steps.
Keep all three in PyTorch through the final two-spin measurement.

.. code-block:: python

   import magicq as mq
   import torch
   from magicq import torch_sweeps as tn, torch_mps as tm

   p = torch.tensor([0.73, 0.35, 0.05], dtype=torch.float64, requires_grad=True)
   g = tn.dmrg(tn.xxz(8, p[0]), mq.MPS.product("01010101"), sweeps=2, max_bond=8)
   out = tn.tdvp(tn.xxz(8, p[1]), g.state, p[2], steps=2, max_bond=8)
   w = tm.local_witness2(out.state, [3, 4])
   print(w.item(), torch.autograd.grad(w, p)[0].tolist())

The three derivatives are approximately −0.1452, 0.0061 and −0.0496.
Use ``device="cuda"`` on the parameter tensor for a CUDA run. For longer
chains use ``checkpoint=True`` in TDVP to recompute local exponentials
during the reverse pass.

Gradients through an environment
--------------------------------

A change to the last site of a periodic square affects the first site's
density through its environment. The four sites below are in row-major
order with legs up, left, down, right, physical.

.. code-block:: python

   from magicq import torch as mt, torch_ctm

   gen = torch.Generator().manual_seed(823)
   a = torch.randn(4, 2, 2, 2, 2, 2, dtype=torch.complex128, generator=gen)
   a.requires_grad_()
   env = torch_ctm.ctmrg(a, rows=2, cols=2, chi=7, iterations=3)
   w = mt.witness2(env.density(0, 0))
   grad, = torch.autograd.grad(w, a)
   print(grad[3].norm().item(), env.min_relative_gap)

The gradient norm on the opposite site is about 0.181 on CPU.
Use ``checkpoint=True`` in CTMRG to trade memory for recomputation.
Both examples use double precision on CPU or CUDA. ROCm is experimental.
These are first derivatives for a finite number of sweeps, locally fixed
ranks and isolated local ground states. Vary the rank and sweep count
to check convergence of both the loss and its gradient. Crossings and
small gaps can invalidate the result. Use a real gauge-invariant loss.

Choosing a backend
------------------

Start on CPU when a problem involves many small matrix decompositions.
Time the same observable on the target device, including transfers that
your workflow requires. For instance, the 48-site XX quench in the
0.5.0 preview took 0.420 s with NumPy on a Colab Xeon and 1.800 s
on the attached L4. Both had maximum neighboring-pair trace distance
:math:`4.46\times 10^{-5}` at the same physical time.

The examples below show how timing changes with workload. Each entry
is a median over three warm calls. The DMRG runs used density and
energy tolerances on the M4 CPU. The last row differentiates the
spin-pair correlation on an infinite Ising lattice using PyTorch
on the same T4. Both methods passed the value and derivative checks.

.. list-table::
   :header-rows: 1

   * - Calculation
     - MagicQ
     - Reference
   * - DMRG, 96 sites, bond 48
     - NumPy, 9.18 s
     - quimb, 10.26 s
   * - DMRG, 128 sites, bond 64
     - NumPy, 33.43 s
     - quimb, 32.20 s
   * - CTMRG response, rank 8
     - PyTorch, 0.571 s
     - YASTN, 21.11 s

The two DMRG cases differ in both size and rank. A crossover cannot
be located from two samples. For protocols and raw data see
``benchmarks/ACCURACY.md`` in the source checkout. Run
``python benchmarks/check_accuracy.py`` to audit the saved measurements
without a GPU.

Large bond dimensions
---------------------

For a real initial state, setting the initial perturbation to zero lets
DMRG keep real double precision when an exact real MPO gauge is available.
Keep the perturbation if the chosen state can be trapped in an invariant
subspace. Check a second start and compare observables.

.. code-block:: python

   import magicq as mq
   from magicq import gpu_sweeps as tn

   h = mq.OperatorMPO.xxz(8)
   start = mq.MPS.product("01" * 4)
   ground = tn.dmrg(h, start, max_bond=16, initial_jitter=0, backend="numpy")
   print(ground.sweep_energies[-1], ground.largest_bond)

Expect an energy near −3.37493260. Change the backend to ``"cuda"`` on
NVIDIA hardware. Use ``real_if_possible=False`` to force complex arithmetic.
The returned state supports complex evolution in either case.

The largest stored bond gives an upper bound on the physical rank.
Run the following from the repository root to check the rank independently.

.. code-block:: console

   python benchmarks/bond_dmrg.py --backend cuda --pairs 11 --real --repeat 4 --profile

This 22-site model starts with rank 1,024. The ground state has 2,048
nonzero Schmidt coefficients across one central cut. A separate dense
check computes the residual and a lower bound on the smallest coefficient.
Look for a positive bound and a residual below :math:`10^{-8}`.

For a longer chain, install quimb 1.16.0 and start from a product state.

.. code-block:: console

   python benchmarks/accuracy_chain.py --task dmrg --backend cuda --gpu-peer --sites 128 --dmrg 64:6 --dmrg-dtype float64

Here ``64:6`` specifies the bond cap and number of round trips. The
program checks all 127 nearest-neighbor pairs. See
``benchmarks/SWEEPS.md`` for the XXZ comparison and its independent reference.

For trainable PyTorch site tensors, pass ``checkpoint=True`` to
``torch_mps.local_witness2`` to recompute transfer segments during
backpropagation. This trades extra computation for lower activation memory.
See ``benchmarks/BONDS.md`` for the measured trade-off on an NVIDIA L4.

All subsystems on CUDA
----------------------

Use a support table to scan several terminal depolarization settings on
one state. The arrays stay on the active GPU. Bit zero denotes site zero.
Mask 5 selects sites 0 and 2. The empty subsystem occupies row zero.

.. code-block:: python

   import cupy as cp
   import magicq as mq
   from magicq import gpu

   state = mq.State.plus(3)
   mq.Circuit(3).t(0).cnot(0, 2).apply(state)
   data = cp.asarray(state.amplitudes())
   table = gpu.support_moments(data)
   for p in (0., .05, .1):
       result = table.moments([p, 0., p])
       print(float(result.witness2[5]))

The CUDA table supports one complex128 vector or density matrix with
1 to 20 qubits. A density matrix still needs exponential storage.
The budget covers the striped sums and Walsh scratch. Account separately
for validation, input, backend reductions, output and the CUDA pool.
The order of additions may vary with scheduling. Use a tolerance near
a witness threshold. On CPU, use ``mq.support_moments(state).region(5)``
to query a single mask without generating every other result.
