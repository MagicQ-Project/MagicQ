from math import sqrt

import magicq as mq

psi = mq.State.zero(2)
mq.Circuit(2).h(0).t(0).cnot(0, 1).apply(psi)
table = mq.support_moments(psi)
a = 0.84
q = a**3 * sqrt((2 + a**2) / 3)
p = 1 - sqrt(q)
pair = table.moments([p, p])[3]  # Mask 0b11 includes both sites.

rho = mq.Density.pure(psi)
for site in (0, 1):
    rho.depolarize(site, p)
mpo = mq.MPO.from_density(rho)
blocks = mq.interval_moments(mpo)
test = mq.interval_projection(mpo)
print("Block      Purity       W2    Margin")
for i, (a, b) in enumerate(zip(blocks.start, blocks.stop)):
    print(f"[{a}, {b})   {blocks.purity[i]:7.4f}  {blocks.witness2[i]:7.4f}  {test.margin[i]:8.4f}")
assert abs(pair.witness2 - blocks.witness2[1]) < 1e-12
