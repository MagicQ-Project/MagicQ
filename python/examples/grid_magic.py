"""Finite open PEPS. Compare a compressed boundary with exact contraction."""

import numpy as np

import magicq as mq

rng = np.random.default_rng(1216)
rows, cols = 4, 5
sites = []
for i in range(rows * cols):
    r, c = divmod(i, cols)
    shape = (1 + (r > 0), 1 + (c > 0), 1 + (r + 1 < rows), 1 + (c + 1 < cols), 2)
    sites.append(rng.normal(size=shape) + 1j * rng.normal(size=shape))
grid = mq.PEPS(rows, cols, sites)
word = "Z" + "I" * (grid.qubits() - 1)
print("Exact", grid.pauli_expectation(word))
for bond in (2, 4, 8, 16):
    estimate = grid.boundary_pauli(word, max_bond=bond)
    print(bond, estimate.value, estimate.discarded_weight_sum)
rho = grid.reduced([0, 1])
print("Block witness", mq.moments(rho).witness2)
