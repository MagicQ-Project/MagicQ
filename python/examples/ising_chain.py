"""Ground state of an open transverse-field Ising chain and the magic of its blocks.

DMRG gives a low-bond-dimension MPS. Local dephasing turns it into a mixed MPO, whose left
blocks get exact Pauli moments and second-order witnesses in one replica sweep, and whose
largest block also gets a sampled witness with a 95% interval.

Run with:  python python/examples/ising_chain.py
"""

import magicq

sites, field = 8, 1.0
options = magicq.DmrgOptions(sweeps=8, truncation=magicq.Truncation(max_bond=4, cutoff=1e-12))
hamiltonian = magicq.OperatorMPO.ising(sites, field)
ground = magicq.dmrg(hamiltonian, magicq.MPS.product("0" * sites), options)
print(f"E0 = {ground.sweep_energies[-1]:.10f}, converged = {ground.sweep_converged}")
print(f"half-chain entanglement = {ground.state.entanglement_entropy(sites // 2):.6f} bits")

mpo = magicq.MPO.pure(ground.state)
for site in range(sites):
    mpo.dephase(site, 0.05)
for length, m in enumerate(mpo.prefix_moments(4), start=1):
    print(f"block of {length} sites: purity = {m.purity:.6f}, W2 = {m.witness2:+.6f} bits")

sampled = mpo.sample_witness2(20000, seed=7, prefix=4)
print(f"sampled W2 of 4 sites: {sampled.witness_bits:+.4f} "
      f"[{sampled.lower_95_bits:+.4f}, {sampled.upper_95_bits:+.4f}] bits")
