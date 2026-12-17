"""Check two-qubit robustness for local depolarization at matched purity.

This two-qubit test checks a particular matched-purity construction. It is
not a general characterization of mixed-state magic. For the block formula
see arXiv:2609.38319 and arXiv:2610.38554. See also arXiv:2605.22603.
"""

from math import sqrt

import magicq as mq
import numpy as np


def prepare(pre, post):
    psi = mq.State.zero(2)
    mq.Circuit(2).h(0).t(0).apply(psi)
    rho = mq.Density.pure(psi)
    for i in (0, 1):
        rho.depolarize(i, 1 - pre)
    mq.Circuit(2).cnot(0, 1).apply(rho)
    for i in (0, 1):
        rho.depolarize(i, 1 - post)
    return rho


def check(a):
    s = a**3
    q = s * sqrt((2 + a * a) / 3)
    data = []
    for name, pre, post, r, k in [
        ("interleaved", a, a, s, a * s),
        ("terminal", 1.0, sqrt(q), q, q),
    ]:
        rho = prepare(pre, post)
        m = mq.moments(rho)
        mat = rho.elements()
        for j in (0, 1):
            np.testing.assert_allclose(
                rho.reduced([j]).elements(), np.eye(2) / 2, rtol=0, atol=1e-12
            )
        expected_u = (1 + 3 * q * q) / 4
        expected_f = (1 + 1.5 * r**4 + 0.5 * k**4) / 4
        # Both decoded flag blocks are equatorial. Work with the unnormalized
        # margins so zero-probability outcomes never require division.
        margins = [(sqrt(2) * abs(r + sign * k) - (1 + sign * r)) / 2 for sign in (1, -1)]
        expected_rom = 1 + sum(max(0, v) for v in margins)
        z = mat[0, 3]
        d = 2 * (abs(z.real) + abs(z.imag) - min(mat[0, 0].real, mat[3, 3].real))
        rom = mq.robustness(rho)
        np.testing.assert_allclose(
            [m.purity, m.fourth_moment, d, rom],
            [expected_u, expected_f, margins[0], expected_rom],
            rtol=0,
            atol=1e-10,
        )
        data.append((name, m.purity, m.fourth_moment, m.witness2, rom, d))
    gap = a**12 * (1 - a * a) * (11 - 5 * a * a) / 72
    np.testing.assert_allclose(data[0][2] - data[1][2], gap, rtol=0, atol=1e-12)
    return data


def threshold(is_terminal):
    low, high = 0.0, 1.0
    for _ in range(60):
        a = (low + high) / 2
        r = a**3
        k = a * r
        if is_terminal:
            k = r = r * sqrt((2 + a * a) / 3)
        if sqrt(2) * (r + k) > 1 + r:
            high = a
        else:
            low = a
    return (low + high) / 2


if __name__ == "__main__":
    print("MagicQ", mq.__version__, "NumPy", np.__version__)
    print("Critical attenuation, terminal / interleaved", threshold(True), threshold(False))
    count = 0
    for step in range(1001):
        rows = check(step / 1000)
        count += int(rows[0][4] <= 1 + 1e-9 < rows[1][4])
        if step == 840:
            print("a=0.84  path  purity  fourth_moment  witness2  robustness  even_margin")
            for row in rows:
                print(row[0], *(f"{x:.12f}" for x in row[1:]))
    print("Checked 1001 matched pairs. Terminal alone outside STAB at", count, "grid points.")
