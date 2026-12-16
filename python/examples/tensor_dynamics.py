"""Short XXZ quench and mixed-state magic on a two-site block."""

import magicq as mq

psi = mq.MPS.product("01" * 6)
h = mq.OperatorMPO.xxz(12)
ground = mq.dmrg(h, psi)
print("Ground energy", ground.sweep_energies[-1], "converged", ground.sweep_converged)
for run in (mq.tebd_xxz(psi, dt=0.025, steps=8), mq.tdvp(h, psi, dt=0.025, steps=8)):
    rho = run.state.reduced([5, 6])
    print("Time", run.times[-1], "energy drift", run.energies[-1] - run.energies[0])
    print("Block purity", rho.purity(), "W2", mq.moments(rho).witness2)
