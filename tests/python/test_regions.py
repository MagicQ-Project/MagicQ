"""End-user interval ordering and filtered witness checks."""

import gc

import magicq as mq
import numpy as np
import pytest


def test_dense_chain_and_mask_queries():
    s = mq.State.plus(4)
    mq.Circuit(4).t(0).cnot(0, 2).t(3).apply(s)
    rho = mq.Density.pure(s)
    rho.depolarize(1, 0.7)
    rho.dephase(3, 0.18)
    m = mq.MPO.from_density(rho)
    short = mq.interval_moments(rho, 3)
    assert len(short) == 9
    for obj in (rho.elements(), m):
        got = mq.interval_moments(obj, 3)
        assert list(zip(got.start, got.stop)) == [
            (i, j) for i in range(4) for j in range(i + 1, min(i + 3, 4) + 1)
        ]
        for k, (i, j) in enumerate(zip(got.start, got.stop)):
            block = rho.reduced(list(range(i, j)))
            w = mq.mixed_witnesses(block, [2])[0]
            assert got.filtered_witness2[k] == pytest.approx(w.filtered_witness, abs=1e-8)
            assert got.witness2[k] == pytest.approx(short.witness2[k], abs=1e-10)
    proj = mq.interval_projection(m, 3, start=2)
    assert len(proj) == 3
    np.testing.assert_array_equal(proj.start, [2, 2, 3])
    assert len(mq.interval_moments(m, stop=0)) == 0
    assert len(mq.interval_projection(m, start=1, stop=1)) == 0
    assert mq.subsystem_moments(rho, subsets=[[2, 0], [], [0]])[0].purity == pytest.approx(
        rho.reduced([0, 2]).purity()
    )
    expected = mq.support_moments(s).moments()[5].witness2
    assert mq.subsystem_moments(s.amplitudes(), subsets=[[0, 2]])[0].witness2 == pytest.approx(
        expected
    )


def test_mixed_and_invalid_intervals():
    rho = mq.Density.maximally_mixed(3)
    assert np.isnan(mq.interval_moments(rho).filtered_witness2).all()
    for options in (
        dict(start=2, stop=1),
        dict(max_length=4),
        dict(max_length=0),
        dict(max_elements=3),
    ):
        with pytest.raises(ValueError):
            mq.interval_moments(rho, **options)
    for selection in ([[0, 0]], [[3]], [[-1]]):
        with pytest.raises(ValueError):
            mq.subsystem_moments(rho, subsets=selection)


def test_filtered_witness_ignores_trace_drift_in_a_depolarized_chain():
    # Rounding a one-site trace up by one ULP can accumulate over the traced
    # exterior. No nonidentity Pauli survives complete depolarization.
    psi = mq.State.zero(1)
    mq.Circuit(1).ry(0, 1.08).rz(0, 0.17).apply(psi)
    rho = mq.Density.pure(psi)
    rho.depolarize(0, 1.0)
    chain = mq.MPO.product([rho] * 64)
    blocks = mq.interval_moments(chain, max_length=1)
    np.testing.assert_allclose(blocks.witness2, -2, rtol=0, atol=1e-11)
    assert np.isnan(blocks.filtered_witness2).all()


@pytest.mark.parametrize("z", [0.00035, 0.01, 0.0125, 0.05])
def test_filtered_witness_near_identity(z):
    # A diagonal qubit has F = (1 + z**4)/2 and filtered W2 = 2 log2 |z|.
    rho = mq.Density.from_matrix(np.diag([1 + z, 1 - z]).astype(complex) / 2)
    expected = 2 * np.log2(z)
    direct = mq.mixed_witnesses(rho, [2])[0].filtered_witness
    assert direct == pytest.approx(expected, abs=1e-10)
    for obj in (rho, mq.MPO.product([rho])):
        filtered = mq.interval_moments(obj).filtered_witness2[0]
        if z**4 / (1 + z**4) <= np.sqrt(np.finfo(float).eps):
            assert np.isnan(filtered)
        else:
            assert filtered == pytest.approx(expected, abs=3e-8)


def test_filtered_witness_underflow_preserves_log_domain_witness():
    z = 0.02
    n = 1075
    rho = mq.Density.from_matrix(np.diag([1 + z, 1 - z]).astype(complex) / 2)
    chain = mq.MPO.product([rho] * n)
    with np.errstate(all="raise"):
        blocks = mq.interval_moments(chain, stop=1)
    # Near the tail, both moments can round to 5e-324 and the identity to
    # zero. Treating these rounded values as resolved loses several bits.
    assert blocks.fourth_moment[-1] < np.finfo(float).tiny
    assert np.isnan(blocks.filtered_witness2[-1])
    assert np.isfinite(blocks.filtered_witness2[999])
    single = 3 * np.log2((1 + z**2) / 2) - np.log2((1 + z**4) / 2)
    assert blocks.witness2[-1] == pytest.approx(n * single, rel=0, abs=1e-9)


def test_mpo_columns_outlive_result_and_input():
    # A view must retain its capsule even after the result and its MPO die.
    def columns():
        psi = mq.State.zero(3)
        mq.Circuit(3).h(0).t(0).cnot(0, 1).apply(psi)
        mpo = mq.MPO.from_density(mq.Density.pure(psi))
        moments = mq.interval_moments(mpo, 2)
        projection = mq.interval_projection(mpo, 2)
        assert isinstance(mpo.interval_moments(2)[0], mq.Moments)
        assert isinstance(mpo.interval_projection(2)[0], tuple)
        return moments.witness2[1:3], projection.margin[1:3]

    w, margin = columns()
    gc.collect()
    # Force additional allocations through the same bindings.
    for _ in range(5):
        chain = mq.MPO.product([mq.Density.maximally_mixed(1)] * 3)
        mq.interval_moments(chain, 2)
        mq.interval_projection(chain, 2)
    assert w.dtype == margin.dtype == np.float64
    assert w.flags.c_contiguous and margin.flags.c_contiguous
    np.testing.assert_allclose(w, [np.log2(4 / 3), -2], atol=1e-12, rtol=0)
    np.testing.assert_allclose(margin, [np.sqrt(2) - 1, -1], atol=1e-12, rtol=0)


def test_empty_queries_skip_sweep_and_keep_shapes():
    s = mq.State.plus(3)
    d = mq.Density.pure(s)
    mpo = mq.MPO.from_density(d)
    for state in (s, d, s.amplitudes(), d.elements(), mpo, mq.State.zero(0)):
        # A single element cannot hold a dense table of eight masks.
        blocks = mq.interval_moments(state, stop=0, max_elements=1)
        assert blocks.start.dtype == blocks.stop.dtype == np.int64
        assert blocks.start.shape == blocks.stop.shape == (0,)
        for v in (blocks.purity, blocks.fourth_moment, blocks.witness2, blocks.filtered_witness2):
            assert v.shape == (0,) and v.dtype == np.float64
    proj = mq.interval_projection(mpo, start=1, stop=1, max_elements=1)
    assert (
        proj.start.shape == proj.stop.shape == proj.margin.shape == proj.probability.shape == (0,)
    )
    # At the native boundary, stop=0 is a sentinel. Equal nonzero bounds are empty.
    assert mq._core._mpo_interval_moments(mpo, 2, 10, 1, 1).shape == (3, 0)
    assert mq._core._mpo_interval_projection(mpo, 2, 10, 1, 1).shape == (2, 0)


@pytest.mark.parametrize(
    ("array", "error"),
    [
        (np.ones(2, dtype=np.complex64), TypeError),
        (np.ones(4, dtype=complex)[::2], TypeError),
        (np.ones(2, dtype=complex), ValueError),
        (np.ones(3, dtype=complex), ValueError),
        (np.zeros((2, 3), dtype=complex), ValueError),
        (np.diag([1.25, -0.25]).astype(complex), ValueError),
    ],
)
def test_empty_queries_validate_array(array, error):
    with pytest.raises(error):
        mq.interval_moments(array, stop=0)


def test_selected_subsets_and_dense_window_order():
    s = mq.State.plus(6)
    mq.Circuit(6).t(0).cnot(0, 2).t(3).cnot(3, 5).apply(s)
    all_rows = mq.subsystem_moments(s)
    for k in (1, 10):
        selected = [[0, 2, 3], list(range(6)), [], [0, 2, 3]] * k
        rows = mq.subsystem_moments(s, subsets=selected)
        np.testing.assert_allclose(
            [m.fourth_moment for m in rows],
            [all_rows[i].fourth_moment for i in [13, 63, 0, 13] * k],
        )
    regions = mq.interval_moments(s, 4, start=1, stop=5)
    for i, j, val in zip(regions.start, regions.stop, regions.fourth_moment):
        assert val == pytest.approx(all_rows[(1 << j) - (1 << i)].fourth_moment)
