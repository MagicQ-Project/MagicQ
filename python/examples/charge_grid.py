"""Charge conservation and the difference between finite and infinite grids."""

import magicq as mq

chain = mq.tebd_u1("01" * 16, dt=0.125, steps=24, truncation=mq.Truncation(128, 1e-12))
print("Peak bond and largest charge block", chain.largest_bond, chain.largest_sector)
print("Central witness", mq.moments(chain.state.reduced([15, 16])).witness2)

grid = mq.PEPS.product(4, 4, "01011010" * 2)
for cap in (2, 3):
    evolved = mq.tebd_2d(grid, dt=0.05, steps=4, max_bond=cap)
    z = evolved.state.boundary_pauli("I" * 10 + "Z" + "I" * 5, max_bond=8)
    print("PEPS bond cap", cap, "central Z", z.value.real)

# This is a separate, infinite, static Ising wave function.
infinite = mq.IPEPS.ising(coupling=0.43, field=0.005)
for chi in (8, 16, 32):
    result = infinite.ctmrg(chi=chi, iterations=200, tolerance=1e-10)
    print("Environment", chi, "converged", result.converged, "Z", result.z)
