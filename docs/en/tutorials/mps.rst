Matrix product states and sampled SRE
=====================================

.. magicq-lesson:: mps

.. code-block:: text
   :caption: Output (the seed lines are sampled)

   cap 1: discarded 0.5, one-site purity 1
   cap 2: discarded 0, one-site purity 0.5
   32 sites: largest bond 2, discarded 0
   seed 1: M2 = 0.423236 +/- 0.0108156  95% interval [0.365652, 0.483214]
   seed 2: M2 = 0.401158 +/- 0.0106484  95% interval [0.344432, 0.460207]
   seed 3: M2 = 0.430995 +/- 0.0108696  95% interval [0.373107, 0.491304]
   replica M2 = 0.415037

``MPS::apply(circuit, {max_bond, cutoff})`` applies gates with a truncated SVD.
``cutoff`` bounds the relative discarded squared singular weight, and ``max_bond`` caps
the bond (zero means no cap). With a cap of 1 the Bell pair is forced into a product
state: half the weight is discarded and the one-site purity is wrongly 1. With cap 2
nothing is lost. ``EvolutionInfo::discarded_weight_sum`` adds the local truncations; it
is a diagnostic, not a global error bound.

The 32-site chain :math:`(|0\cdots0\rangle + e^{i\pi/4}|1\cdots1\rangle)/\sqrt 2` would need
:math:`2^{32}` dense amplitudes but has bond dimension 2. It is a Clifford image of
:math:`T|+\rangle|0\rangle^{\otimes 31}`, so :math:`M_2 = \log_2(4/3)`.

``sample_sre2(samples, seed)`` draws Pauli strings from the MPS and returns a point
estimate, its standard error and a distribution-free Hoeffding 95 % interval. The three
seeds scatter by about one standard error around the exact value, which lies inside
every interval. ``MPO::pure(psi).replica_moments()`` gives the exact value by an
integer-replica contraction; its cost grows steeply with the bond dimension, while
sampling cost grows with the number of draws.
