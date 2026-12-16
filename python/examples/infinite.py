"""Compute every local moment and fit a gate crossing a cell boundary."""

import numpy as np

import magicq as mq

rng = np.random.default_rng(75)
shape = (2, 2, 2, 2, 2)  # up, left, down, right, spin
tensors = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(4)]
cell = mq.UnitCellIPEPS(2, 2, tensors)
for chi in (8, 16):
    moments = cell.ctmrg_all(chi=chi)
    if not all(m.converged for m in moments):
        raise RuntimeError("Check the CTM residuals and increase iterations or chi.")
    # The right neighbour of site 1 is site 0 in the next copy of the cell.
    gate = mq.full_update_infinite(cell, 1, 0, dt=0.1, chi=chi, sweeps=16)
    if not (gate.environment_converged and gate.converged):
        raise RuntimeError("Check the CTM and ALS tolerances separately.")
    after = gate.state.ctmrg(0, 0, chi=chi)
    if not after.converged:
        raise RuntimeError("Increase the post-gate CTM sweep budget.")
    print("chi", chi, "Z before and after", moments[0].z, after.z)
    print("Fit errors", gate.initial_error, gate.final_error, "correction", gate.metric_correction)
