"""Exact spin-index factorization and the dense-channel fallback."""

import numpy as np
import pytest
from magicq import OperatorMPO, gpu_sweeps as gs
from magicq._pair import PairAction, compile_pair


@pytest.fixture(params=["cpu", "gpu"])
def xp(request):
    if request.param == "cpu":
        return np
    cp = pytest.importorskip("cupy")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("No GPU")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("No GPU driver")
    return cp


@pytest.mark.parametrize("case", ["strings", "xxz", "arbitrary"])
@pytest.mark.parametrize("real", [False, True])
def test_two_site(xp, case, real):
    if case == "strings":
        op = OperatorMPO.pauli_sum(
            [(1, "XXIIII"), (-2, "XIXIII"), (2, "IIYYII"), (1, "IIIIXX"), (0.3, "ZIIIIZ")]
        )
    else:
        op = OperatorMPO.xxz(6, 0.81)
    weights = op.tensors()
    if real:
        weights = gs._real_gauge(weights)
    wl = weights[2].reshape(5, 2, 2, 5).transpose(3, 2, 1, 0).reshape(20, 5)
    wr = weights[3].reshape(5, 2, 2, 5).transpose(0, 2, 1, 3).reshape(20, 5)
    rng = np.random.default_rng(451)

    def values(shape):
        arr = rng.normal(size=shape)
        return arr if real else arr + 1j * rng.normal(size=shape)

    if case == "arbitrary":
        wl = np.zeros_like(wl)
        wr = np.zeros_like(wr)
        for g in range(4):
            wl[g * 4 : g * 4 + 4, g // 2] = values(4)
            wr[g * 4 : g * 4 + 4, 2] = values(4)
    plan = compile_pair(wl, wr)
    assert plan is not None
    if case == "xxz":
        assert len(plan.dense) == 2 and len(plan.terms) == 1
    if case == "strings":
        assert any(length >= 2 for _, _, length in plan.runs)
    if case == "arbitrary":
        assert len(plan.terms) == 2
    left, right = xp.asarray(values((5, 13, 13))), xp.asarray(values((5, 7, 7)))
    x = xp.asarray(values((26, 14)))
    dl = gs._project(left, xp.asarray(wl), True)
    dr = gs._project(right, xp.asarray(wr), False)
    expected = sum(a @ x @ b.T for a, b in zip(dl, dr))
    ii = list(plan.dense)
    pair = PairAction(xp, plan, left, right, dl[ii] if ii else None, dr[ii] if ii else None)
    for scale in (1, -0.51):
        y = pair((scale * x).ravel()).reshape(x.shape)
        np.testing.assert_allclose(gs._host(y), gs._host(scale * expected), atol=1e-10, rtol=1e-12)


def test_no_structural_rounding():
    w = np.tile(np.eye(2).reshape(-1, 1), (3, 2))
    w[:, 1] = 1.0e-200
    assert compile_pair(w, w) is None
    assert compile_pair(w * 0, w) is None


def test_retry_finite_svd(monkeypatch):
    svd = np.linalg.svd
    calls = []

    def once(t, **kw):
        calls.append(t.shape)
        if len(calls) == 1:
            raise np.linalg.LinAlgError("SVD did not converge")
        return svd(t, **kw)

    rng = np.random.default_rng(11)
    x = rng.normal(size=(17, 5)) + 1j * rng.normal(size=(17, 5))
    monkeypatch.setattr(np.linalg, "svd", once)
    u, s, vh = gs._split_svd(np, x)
    assert calls == [(17, 5), (5, 17)]
    np.testing.assert_allclose((u * s) @ vh, x, atol=1e-13)
    calls.clear()
    with pytest.raises(np.linalg.LinAlgError):
        gs._split_svd(np, np.full((5, 4), np.nan))
    assert len(calls) == 1
