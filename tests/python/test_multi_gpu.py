"""Row reductions, device assignment and CUDA integration."""

import numpy as np
import pytest

import magicq as mq
from magicq import gpu, multi_gpu as mg


def test_schedule():
    assert mg._parts(8, 3) == [(0, 2), (2, 5), (5, 8)]
    assert mg._devices(5, None, 3) == (0, 1, 2)
    assert mg._devices(5, [3, 1], 3) == (3, 1)
    for bad in ([1, 1], [], [-1], [5]):
        with pytest.raises(ValueError):
            mg._devices(5, bad, 3)
    with pytest.raises(ValueError):
        mg._parts(1, 2)
    for x in (np.eye(2), np.empty((2, 3), complex), np.zeros(3, complex)):
        with pytest.raises((TypeError, ValueError)):
            mg.moments(x)
    assert mg._host(mq.State.plus(3), None).shape == (8,)
    assert mg._host(mq.Density.maximally_mixed(3), None).shape == (8, 8)


def test_combine_before_log():
    # T state, grouped by x=0 and x=1.
    r = mg._merge([np.array([1, 0, 1, 0]), np.array([0, 1, 0, 0.5])], 2)
    assert r.purity == 1
    assert r.sre2 == pytest.approx(np.log2(4 / 3))
    np.testing.assert_allclose(r.weight_fourth, [0.5, 0.25])


def cuda_devices():
    cp = pytest.importorskip("cupy")
    try:
        n = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("No GPU driver")
    if n < 1 or cp.cuda.runtime.is_hip:
        pytest.skip("Requires CUDA")
    return cp, n


@pytest.mark.parametrize("bits,mixed", [(5, False), (5, True), (13, False)])
def test_shards(bits, mixed):
    cp, _ = cuda_devices()
    d = 2**bits
    rng = np.random.default_rng(401)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v /= np.linalg.norm(v)
    a = 0.7 * np.outer(v, v.conj()) + 0.3 * np.eye(d) / d if mixed else v
    ref = mq.moments(a)
    budget = 2**20 if bits == 13 else 192
    out = mg.moments(a, workspace_bytes=budget)
    assert mg.fourth_moment(a, workspace_bytes=budget) == pytest.approx(ref.fourth_moment)
    # Uneven boundaries and forced workspace subdivisions even on one GPU.
    buf = cp.asarray(a)
    parts = [
        gpu._compute(buf, None, False, budget, False, row_range=span).get()
        for span in mg._parts(d, 3)
    ]
    for result in (mg._merge(parts, d), out):
        for key in vars(result):
            np.testing.assert_allclose(
                getattr(result, key), getattr(ref, key), atol=1e-11, rtol=1e-11
            )
    if bits == 5:
        batch = np.stack(
            [
                np.roll(a, i, axis=0) if not mixed else np.roll(a, (i, i), axis=(0, 1))
                for i in range(7)
            ]
        )
        kind = "density" if mixed else "state"
        x = mg.batch_moments(batch, kind=kind)
        refs = mq.batch_moments(batch, kind=kind)
        np.testing.assert_allclose(x.weight_second, [m.weight_second for m in refs], atol=1e-11)
        np.testing.assert_allclose(x.witness2, [m.witness2 for m in refs], atol=1e-11)
    with pytest.raises(ValueError):
        mg.moments(2 * a)
    with pytest.raises(MemoryError):
        mg.moments(a, workspace_bytes=1)


def test_two_physical_devices():
    cp, n = cuda_devices()
    if n < 2:
        pytest.skip("Requires two physical CUDA devices")
    before = cp.cuda.Device().id
    s = mq.State.plus(6)
    mq.Circuit(6).t(2).apply(s)
    a = mg.moments(s, devices=[1, 0])
    assert a.sre2 == pytest.approx(mq.moments(s).sre2)
    assert cp.cuda.Device().id == before


def test_distributed_records():
    import json
    from dataclasses import asdict, replace

    a = mg.MomentShard(2, "1" * 64, 0, 1, (1.0, 0.0, 1.0, 0.0))
    b = replace(a, start=1, stop=2, bins=(0.0, 1.0, 0.0, 0.5))
    records = [mg.MomentShard(**json.loads(json.dumps(asdict(s)))) for s in (b, a)]
    assert mg.merge_shards(records).sre2 == pytest.approx(np.log2(4 / 3))
    for bad in (
        [],
        [a],
        [b],
        [a, a, b],
        [a, replace(b, input_sha256="f" * 64)],
        [a, replace(b, bins=(0.0, np.nan, 0.0, 0.5))],
        [a, replace(b, bins=a.bins)],
    ):
        with pytest.raises(ValueError):
            mg.merge_shards(bad)
    with pytest.raises(ValueError):
        mg.moment_shard(mq.State.plus(1), 2, 2)


def test_distributed_gpu():
    cuda_devices()
    state = mq.State.plus(7)
    mq.Circuit(7).t(0).apply(state)
    parts = [mg.moment_shard(state, r, 3) for r in range(3)]
    assert mg.merge_shards(parts).sre2 == pytest.approx(mq.moments(state).sre2)
    with pytest.raises(ValueError):
        mg.merge_shards([mg.moment_shard(mq.State.plus(7), 0, 3), *parts[1:]])
