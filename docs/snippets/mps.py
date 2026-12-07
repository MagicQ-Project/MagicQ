import magicq

n = 32                                                # 2^32 amplitudes if dense
psi = magicq.MPS.product("0" * n)
encode = magicq.Circuit(n).h(0).t(0)
for q in range(n - 1):
    encode.cnot(q, q + 1)
info = psi.apply(encode, magicq.Truncation(8, 1e-14))
print(f"largest bond {info.largest_bond}, discarded {info.discarded_weight_sum:g}")

e = psi.sample_sre2(2000, 1)
print(f"sampled M2 = {e.value:.6f} +/- {e.standard_error:.6f}, "
      f"95% interval [{e.lower_95:.6f}, {e.upper_95:.6f}]")
print(f"replica M2 = {magicq.MPO.pure(psi).replica_moments().sre2:.6f}")
