"""Entangle a qubit with a qutrit in an infinite array of independent dimers."""

import numpy as np

import magicq as mq

# The axes are up, left, down, right and physical. Only the shared bond has rank 2.
a = np.zeros((1, 1, 1, 2, 2), complex)
b = np.zeros((1, 2, 1, 1, 3), complex)
a[0, 0, 0, 0, 0] = b[0, 0, 0, 0, 0] = 1
cell = mq.UnitCellIPEPS(1, 2, [a, b])

# Rotate |00> into (|00> + i|12>)/sqrt(2). The pair index is 3 * qubit + qutrit.
gate = np.eye(6, dtype=complex)
gate[np.ix_([0, 5], [0, 5])] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
fit = mq.full_update_gate(cell, 0, 1, gate, chi=4)
rho = fit.state.ctmrg_density(0, 1, chi=4)
if not (fit.environment_converged and fit.converged and rho.converged):
    raise RuntimeError("Inspect the environment and local fit residuals.")
np.testing.assert_allclose(rho.data, np.diag([0.5, 0, 0.5]), atol=1e-10)
print("Qutrit populations:", rho.data.diagonal().real)
