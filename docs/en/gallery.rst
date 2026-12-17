Research gallery
================

Run any of the seven notebooks on a CPU in Colab. Start with the supplied parameters, then change a noise strength, a field or a circuit depth. The final example uses PyTorch.

.. _en-placement:

Equal purity, different magic
-----------------------------

Prepare a T state and a second qubit in :math:`|0\rangle`. Apply local depolarization
on both sides of a CNOT, then repeat with noise only after the gate. Adjust the
noise strengths to give both pairs the same purity. Each qubit on its own is
maximally mixed in both experiments.

At a Bloch retention of :math:`a=0.84`, both pairs have purity 0.487618. The
second-order witness is negative for both. Yet the terminal circuit has robustness
1.014584, while the interleaved circuit gives a stabilizer mixture with robustness
one. Run the :ref:`0.8.0 example <en-regions>` to see how the even-parity projection
detects magic. The shaded interval marks where only the terminal circuit retains
magic for these two noise schedules.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/main/python/examples/gallery/placement.ipynb>`__  `Notebook <https://github.com/MagicQ-Project/MagicQ/blob/main/python/examples/gallery/placement.ipynb>`__

.. image:: /_static/gallery/placement.svg
   :alt: Robustness first exceeds one at 0.83262 for terminal noise and 0.85169 for interleaved noise.
   :class: mq-gallery
   :width: 100%

.. _en-noise:

Magic under depolarization
--------------------------

Sweep the noise strength of a depolarized T state and compare exact log-robustness with a second-order magic witness. At 20% noise, log-robustness still detects magic while the witness has already dropped below zero.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb>`__  `Notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb>`__

.. image:: /_static/gallery/noise.svg
   :alt: Magic under depolarization
   :class: mq-gallery
   :width: 100%

.. _en-mpemba:

The magic Mpemba effect
-----------------------

Average over 96 disorder realizations for six spins with different initial tilts. Follow the relaxation curves as the state with less initial magic overtakes the other state. Compare the crossing qualitatively with the series in the `original study <https://arxiv.org/abs/2610.08769>`__.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb>`__  `Notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb>`__

.. image:: /_static/gallery/mpemba.svg
   :alt: The magic Mpemba effect
   :class: mq-gallery
   :width: 100%

.. _en-criticality:

Magic near the Ising transition
-------------------------------

Solve open Ising chains of 6, 8 and 10 spins. Check DMRG ground-state energies against the free-fermion solution, then sweep the transverse field to track the peak in stabilizer Rényi entropy per spin.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb>`__  `Notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb>`__

.. image:: /_static/gallery/criticality.svg
   :alt: Magic near the Ising transition
   :class: mq-gallery
   :width: 100%

.. _en-spreading:

Local magic in an XX chain
--------------------------

Rotate the central spin of an XX chain and track single-site robustness as the disturbance spreads. Compare TEBD and TDVP with the exact evolution in the vacuum and single-excitation sectors.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb>`__  `Notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb>`__

.. image:: /_static/gallery/spreading.svg
   :alt: Local magic in an XX chain
   :class: mq-gallery
   :width: 100%

.. _en-haar:

Magic spreading in random circuits
----------------------------------

Apply layers of Haar-random two-qubit gates to adjacent qubits, starting from the all-zero state. Track the second-order stabilizer Rényi entropy as it approaches the Haar value. The notebook simulates 256 eight-qubit circuits on your CPU. It then reads archived results for larger chains up to 1,024 qubits, where the gap per qubit follows nearly the same exponential decay.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/main/applications/haar.ipynb>`__  `Notebook <https://github.com/MagicQ-Project/MagicQ/blob/main/applications/haar.ipynb>`__  `Methods <https://github.com/MagicQ-Project/MagicQ/blob/main/applications/haar.md>`__  `Paper <https://doi.org/10.1038/s41467-025-57704-x>`__

.. raw:: html
   :file: ../_templates/haar.html

.. _en-gradients:

Optimizing circuit magic
------------------------

Use PyTorch to differentiate the stabilizer Rényi entropy with respect to a rotation angle. Optimize the circuit by gradient ascent and check the final angle against a fine parameter scan.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb>`__  `Notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb>`__

.. image:: /_static/gallery/gradients.svg
   :alt: Optimizing circuit magic
   :class: mq-gallery
   :width: 100%
