Hardware guide
==============

Start on the CPU. Use a GPU for larger repeated contractions when the
state fits device memory. Run :doc:`frontend` to check your local backend.
The :doc:`CPU measurements <performance>` cover timing protocols and
:doc:`accelerated` gives commands for individual GPU tests.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Device
     - Tested scope
   * - CPU
     - C++17 kernels, circuits, tensor networks and NumPy solvers.
   * - NVIDIA
     - CUDA 13 on A100 and T4. Full chain and gradient tests on A100.
   * - Apple Metal
     - Selected PyTorch observables on M4 in single precision.
   * - Multiple GPUs
     - One 18-qubit Pauli transform split between two CUDA hosts. Each DMRG solve stays on one device.
   * - AMD
     - Experimental HIP backend. Physical ROCm validation remains open.

A single-host multi-GPU run remains unverified. The two-host reduction
agreed with a single-device calculation to within 3.18 × 10⁻²¹ in absolute
terms. It measures correctness only.

DMRG at matched accuracy
------------------------

Both solvers used one A100, real double precision, identical product states,
bond cap 64 and six bidirectional sweeps. The times below are medians of
three calls after one warmup. They include uploads and return of the
state. The quimb 1.16.0 adapter uses CuPy local eigensolvers. Krylov
stopping criteria differ.

.. list-table::
   :header-rows: 1

   * - Chain
     - MagicQ
     - quimb + CuPy
     - Time ratio
   * - XX, 128 spins
     - **21.47 s**
     - 79.31 s
     - 3.69
   * - XXZ, 96 spins
     - **12.13 s**
     - 42.33 s
     - 3.49

The ratio divides peer time by MagicQ time. Every run passed a limit of
10⁻⁷ in energy error per site and 10⁻⁴ in trace distance on every adjacent
pair. The XX reference is the free-fermion solution. For XXZ at anisotropy
0.75 the independent reference comes from TeNPy with bond cap 160.

Large bonds
-----------

A separate 22-site model has an exact ground state of eleven nested Bell
pairs. A full sweep reaches rank 2,048 at one central cut. The real A100
solver took 2.516 s with a live CuPy pool peak of 2,454 MiB. This memory
measure excludes allocations outside the pool. The result cannot predict
long-chain performance at sustained rank 2,048. For individual contractions
with bond dimension 512 on the T4, quimb recorded a shorter median.

`Protocols and raw measurements <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/benchmarks/SWEEPS.md>`_
· `Two-host verification <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/docs/PHYSICAL_DEVICES.md>`_
