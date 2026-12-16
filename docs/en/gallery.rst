Notebook gallery
================

Open a notebook in Colab and run the cells in order. Each example
works on a CPU. The last one uses PyTorch. Compare your results with
the plots before changing a physical parameter.

.. tip::

   **Magic spreading in random circuits**

   Track the gap to the Haar value in random circuits from 8 to 1,024 qubits.

   `Explore Figure 2 <../_static/haar.html>`__ · `Run in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/main/applications/haar.ipynb>`__

.. _en-noise:

Magic under noise
-----------------

Depolarize a T state. Compare the logarithm of robustness with the second-order witness. Between about 0.157 and 0.293, a nonpositive witness is inconclusive even though robustness still detects magic.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb>`__ · `View notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/noise.ipynb>`__

.. image:: /_static/gallery/noise.png
   :alt: Magic under noise
   :class: mq-gallery
   :width: 100%

.. _en-mpemba:

Magic Mpemba effect
-------------------

Follow six localized spins over 96 disorder realizations. A state with almost no initial magic overtakes one with more magic. Compare the ordering of the relaxation curves with `Fig. 1(c) of the study <https://arxiv.org/abs/2610.08769>`_. The comparison is qualitative.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb>`__ · `View notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/mpemba.ipynb>`__

.. image:: /_static/gallery/mpemba.png
   :alt: Magic Mpemba effect
   :class: mq-gallery
   :width: 100%

.. _en-criticality:

Finite Ising chains
-------------------

Locate peaks of the stabilizer Rényi entropy density on open chains of 6, 8 and 10 spins. Check the DMRG energies against the free-fermion solution before interpreting the finite-size peaks.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb>`__ · `View notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/criticality.ipynb>`__

.. image:: /_static/gallery/criticality.png
   :alt: Finite Ising chains
   :class: mq-gallery
   :width: 100%

.. _en-spreading:

Magic propagation
-----------------

Rotate the central spin of an XX chain. Map the one-site robustness in space and time. Compare TEBD and TDVP with an exact calculation in the vacuum and one-excitation sectors.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb>`__ · `View notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/spreading.ipynb>`__

.. image:: /_static/gallery/spreading.png
   :alt: Magic propagation
   :class: mq-gallery
   :width: 100%

.. _en-gradients:

Differentiable circuits
-----------------------

Tune a rotation angle by differentiating the stabilizer Rényi entropy through a controlled gate in PyTorch. Check the optimum against the full angle scan.

.. container:: mq-pair

   `Open in Colab <https://colab.research.google.com/github/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb>`__ · `View notebook <https://github.com/MagicQ-Project/MagicQ/blob/v0.7.0/python/examples/gallery/gradients.ipynb>`__

.. image:: /_static/gallery/gradients.png
   :alt: Differentiable circuits
   :class: mq-gallery
   :width: 100%
