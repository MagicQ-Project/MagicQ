"""A degenerate three-qubit robustness optimum from a connected noisy chain."""

import math

import magicq as mq
import pytest


def test_robustness_degenerate_ratio_tie():
    # Seed 56046 from the noise-placement example, depth 2, calibrated
    # terminal dephasing. The old absolute pivot cutoff admitted a
    # numerically positive but linearly dependent entering column.
    rho = mq.Density.pure(mq.State.plus(8))
    for signs, hadamards, gates in (
        ("+-++-+-+", (2, 3, 4), ((1, 0), (3, 2), (4, 5), (7, 6))),
        ("------++", (2, 4, 5, 6, 7), ((2, 1), (3, 4), (5, 6))),
    ):
        layer = mq.Circuit(8)
        for i, sign in enumerate(signs):
            layer.rz(i, math.pi / 4 if sign == "+" else -math.pi / 4)
            if i in hadamards:
                layer.h(i)
        for control, target in gates:
            layer.cnot(control, target)
        layer.apply(rho)
    for i in range(8):
        rho.dephase(i, 0.0791300781046812)
    block = rho.reduced([3, 4, 5])
    # Verified by an independent Clifford-orbit enumeration and HiGHS LP.
    expected = 1.4709358837241002
    assert mq.robustness(block) == pytest.approx(expected, rel=0, abs=1e-9)
    mq.Circuit(3).h(0).apply(block)
    assert mq.robustness(block) == pytest.approx(expected, rel=0, abs=1e-9)
