"""Charge-conserving chains and a complex periodic cell."""

import numpy as np

import magicq as mq

bits = "01" * 8
ground = mq.dmrg_u1(bits)
print("Energy", ground.sweep_energies[-1], "converged", ground.sweep_converged)
run = mq.tdvp_u1(bits, 0.05, 8)
print("Energy drift", run.energies[-1] - run.energies[0])

grid = mq.PEPS.product(2, 2, "0110")
labels = [[0]] * 4
print("Parity", grid.boundary_u1("ZZZZ", labels, labels))
finite = mq.full_update(grid, 0, 1, 0.1, max_bond=2)
print("Finite error", finite.final_error)

rng = np.random.default_rng(17)
shape = (2, 2, 2, 2, 2)
sites = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(4)]
cell = mq.UnitCellIPEPS(2, 2, sites)
for padding in (1, 2):
    update = mq.full_update_cell(cell, 0, 1, 0.1, padding=padding)
    print("Padding", padding, "local error", update.initial_error, update.final_error)
    for chi in (4, 8):
        m = update.state.observe(0, 0, chi=chi, iterations=6)
        print("Boundary", chi, "Z", m.z, "residual", m.residual, "converged", m.converged)
