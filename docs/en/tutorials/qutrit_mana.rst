Qutrit mana
===========

Definition and the Strange state: Veitch et al., New J. Phys. 16, 013009 (2014),
doi:10.1088/1367-2630/16/1/013009.

.. magicq-lesson:: qutrit_mana

.. code-block:: text
   :caption: Output (exact)

   one Strange qutrit: 0.736966 bits
   two independent copies: 1.473931 bits
   one qutrit, 25% white noise: 0.530515 bits

For odd dimensions the Gross Wigner function :math:`W_\rho(u)` is a quasi-probability
distribution, and mana is :math:`\log_2\sum_u |W_\rho(u)|`. It is zero for states with a
nonnegative Wigner function. The Strange state :math:`(|1\rangle - |2\rangle)/\sqrt 2`
has mana :math:`\log_2(5/3) = 0.736966`; mana is additive, so two copies give twice
that.

``mana_qutrit_state`` takes normalized amplitudes of :math:`m` qutrits and streams the
Wigner function with :math:`O(3^m)` scratch memory, without forming the density matrix.
``mana_qutrit`` takes a row-major density matrix, here
:math:`0.75\,|S\rangle\langle S| + 0.25\,I/3`.
