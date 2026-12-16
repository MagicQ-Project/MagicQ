Research gallery
================

Run any of the six notebooks on a CPU in Colab. Start with the supplied parameters, then change a noise strength, a field or a circuit depth. The final example uses PyTorch.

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

Apply layers of Haar-random two-qubit gates to adjacent qubits, starting from the all-zero state. Track the second-order stabilizer Rényi entropy as it approaches the Haar value. For large chains up to 1,024 qubits, the gap per qubit follows nearly the same exponential decay.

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
