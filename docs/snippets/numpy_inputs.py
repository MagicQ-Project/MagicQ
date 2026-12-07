import numpy as np

import magicq

# T|+> as a complex128 vector; qubit 0 is the least significant bit of the index.
t_plus = np.array([1, np.exp(0.25j * np.pi)]) / np.sqrt(2)
amplitudes = t_plus.copy()

# Borrowed: moments() reads a C-contiguous complex128 array in place, without a copy.
print(f"moments(array):    M2 = {magicq.moments(amplitudes).sre2:.6f} bits")

# Copied: State() keeps its own copy, so later writes to the array do not reach it.
psi = magicq.State(amplitudes)
amplitudes[:] = [1, 0]
print(f"after the write:   M2 = {magicq.moments(amplitudes).sre2:.6f} bits (array), "
      f"{magicq.moments(psi).sre2:.6f} bits (State)")

# Copied out: amplitudes() returns a new array on every call.
out = psi.amplitudes()
out[:] = 0
print("State unchanged:  ", np.allclose(psi.amplitudes(), t_plus))

# A square complex128 matrix is borrowed the same way; Density.from_matrix() copies it.
rho = np.outer(t_plus, t_plus.conj())
print(f"moments(matrix):   M2 = {magicq.moments(rho).sre2:.6f} bits")
print(f"Density copy:      M2 = {magicq.moments(magicq.Density.from_matrix(rho)).sre2:.6f} bits")

# Borrowing never converts: other dtypes and strided views raise TypeError.
strided = np.array([1, 0, 0, 0], dtype=complex)[::2]   # [1, 0], but not contiguous
for label, bad in (("int64 array", np.array([1, 0])), ("strided view", strided)):
    try:
        magicq.moments(bad)
    except TypeError:
        print(f"{label}: TypeError")
