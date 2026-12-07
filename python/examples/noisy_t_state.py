"""Magic of a T state under depolarizing noise: witness versus exact robustness.

Run with:  python python/examples/noisy_t_state.py
"""

import math

import numpy as np

import magicq

psi = magicq.State.plus(1)
magicq.Circuit(1).t(0).apply(psi)  # T|+>
print(f"pure:  <X> = {magicq.pauli_expectation(psi, 1, 0):.6f}, "
      f"M2 = {magicq.moments(psi).sre2:.6f} bits")

for p in (0.0, 0.1, 0.1566, 0.2, 0.29, 0.3):
    rho = magicq.Density.pure(psi)
    rho.depolarize(0, p)
    w2 = magicq.moments(rho).witness2
    log_rom = math.log2(magicq.robustness(rho))
    verdict = "certified" if w2 > 0 else "undecided"
    print(f"p = {p:6.4f}   W2 = {w2:+.6f} bits ({verdict})   log2 RoM = {log_rom:.6f}")

# The same moments from a NumPy array, read in place without building a State or Density.
amplitudes = psi.amplitudes()
matrix = np.outer(amplitudes, amplitudes.conj())
print("borrowed:", magicq.moments(amplitudes).sre2, magicq.fourth_moment(matrix))
