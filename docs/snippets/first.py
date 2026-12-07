import math
import magicq

psi = magicq.State.plus(1)
magicq.Circuit(1).t(0).apply(psi)                     # T|+>
print(f"<X>      = {magicq.pauli_expectation(psi, 1, 0):.6f}")
print(f"M2       = {magicq.moments(psi).sre2:.6f} bits")

rho = magicq.Density.pure(psi)
rho.depolarize(0, 0.2)                                # 20 % depolarizing noise
print(f"log2 RoM = {math.log2(magicq.robustness(rho)):.6f}")
print(f"W2       = {magicq.moments(rho).witness2:.6f} bits")
