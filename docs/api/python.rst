Python API
==========

The ``magicq`` package wraps the C++ library with nanobind. Class, function and argument
names follow the C++ spellings, so the :doc:`C++ reference <cpp/index>` also describes the
numerical behaviour of each call: qubit 0 is the least significant bit, Pauli strings are
given by X and Z bit masks, and entropies are in bits unless a name says nats.

The package binds the C++ API except for two parts, which are C++ only: ``models.hpp``, the
model routines behind the worked examples (``EdgeReplica``, ``ising_ring_moment``,
``haar_charge_gate``, ``annealed_brickwork_onset`` and ``diffusive_charge_kernel``, with their
result types ``GaussianMoment`` and ``ChargeKernelMoment``), and the streaming function
``pauli_blocks`` with its callback type ``PauliBlock``. Where C++ uses ``Amplitudes``, Python
uses NumPy arrays, a vector for a state and a matrix for a density matrix; ``SiteTensor``
values are NumPy arrays of shape (left, physical, right), and ``Complex`` values are Python
complex numbers.

The overview below is the package docstring. The entries after it are generated from
``magicq/_core.pyi``, the type stub that nanobind writes from the compiled module when the
wheel is built, so every signature and overload is one the installed module accepts. A
name the stub does not cover is documented by autodoc from the module itself. The
documentation build fails if any name in ``magicq.__all__`` is missing from this page.

.. automodule:: magicq
   :no-members:

.. magicq-python-api::

Accelerated calculations
------------------------

For a first example see :doc:`../en/accelerated` or :doc:`../zh/accelerated`.
The default package works without CuPy. Device arrays and scratch space
belong to the active CUDA device. The CUDA transform uses complex128. PyTorch accepts single or double
precision where available.

.. autoclass:: magicq.measurements.NoiseScan
   :members:

.. automodule:: magicq.gpu
   :members: DeviceMoments, moments, fourth_moment, sre2

.. automodule:: magicq.gpu_evolution
   :members: noisy_layers, GpuMPS

Restartable calculations
------------------------

.. automodule:: magicq.workflows
   :members: MPSCheckpoint, from_tenpy, save_mps, load_mps, run_xxz


Chain solvers
-------------

.. automodule:: magicq.gpu_sweeps
   :members: dmrg, tdvp, batch_dmrg, batch_tdvp, GroundState, TimeEvolution

Periodic environments
---------------------

.. automodule:: magicq.gpu_ctm
   :members: ctmrg, batch_ctmrg, CtmResult

Distributed measurements
------------------------

.. automodule:: magicq.multi_gpu
   :members: moments, fourth_moment, batch_moments, HostMoments, moment_shard, merge_shards, MomentShard

Differentiable calculations
---------------------------

.. automodule:: magicq.torch
   :members: TensorMoments, moments, fourth_moment, sre2, witness2, apply_gate, evolve, depolarize

.. automodule:: magicq.torch_mps
   :members: reduced, local_witness2, apply_gate

.. automodule:: magicq.torch_sweeps
   :members: xxz, dmrg, tdvp, GroundState, TimeEvolution

.. automodule:: magicq.torch_ctm
   :members: ctmrg, CtmResult

Python ground states
--------------------

``magicq.dmrg`` supports both the original native signature documented
above and the convenience interface below. See the
:doc:`English guide <../en/frontend>` or :doc:`中文指南 <../zh/frontend>`.

.. automodule:: magicq.models
   :members: xxz, ising

.. autofunction:: magicq.frontend.dmrg
