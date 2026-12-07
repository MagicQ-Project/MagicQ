Noise channels
==============

.. magicq-lesson:: noise

.. code-block:: text
   :caption: Output (exact)

   clean        X=0.707107  Y=0.707107  Z=0  purity=1
   depolarize   X=0.565685  Y=0.565685  Z=0  purity=0.82
   dephase      X=0.565685  Y=0.565685  Z=0  purity=0.82
   damp         X=0.632456  Y=0.632456  Z=0.2  purity=0.92
   bit flip     X=0.707107  Y=0.424264  Z=0  purity=0.84

Every channel acts in place on one qubit with strength :math:`p = 0.2`. The Bloch
vector of :math:`T|+\rangle` is :math:`(1, 1, 0)/\sqrt 2`, and the purity of one qubit is
:math:`(1 + |r|^2)/2`.

* ``depolarize(q, p)`` scales all three components by :math:`1-p`.
* ``dephase(q, p)`` scales X and Y by :math:`1-p`; Z is unchanged.
* ``amplitude_damp(q, p)`` moves population from :math:`|1\rangle` to :math:`|0\rangle`:
  X and Y scale by :math:`\sqrt{1-p} = 0.894`, and Z becomes :math:`(1-p)Z + p = 0.2`.
* ``apply_kraus(sites, ops)`` applies any channel given by row-major Kraus operators.
  Here :math:`K_0 = \sqrt{1-p}\,I` and :math:`K_1 = \sqrt p\,X` form a bit flip, which
  keeps X and scales Y and Z by :math:`1-2p = 0.6`.

Depolarizing and dephasing give the same numbers here only because :math:`Z = 0`.
