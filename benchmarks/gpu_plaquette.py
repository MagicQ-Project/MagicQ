"""Check CTMRG against an independent four-spin wavefunction and YASTN."""

import argparse
import json

import numpy as np

import magicq as mq
from magicq import gpu_ctm
from gpu_ctm import _yastn_case


def pauli(rho):
    return [2 * rho[1, 0].real, 2 * rho[1, 0].imag, (rho[0, 0] - rho[1, 1]).real]


def plaquette():
    """Cut the bonds across cell boundaries, leaving four entangled spins per cell."""
    rng = np.random.default_rng(42)
    d = 2
    shapes = [(1, 1, d, d, 2), (1, d, d, 1, 2), (d, 1, 1, d, 2), (d, d, 1, 1, 2)]
    tensors = [rng.normal(size=s) + 1j * rng.normal(size=s) for s in shapes]
    cell = mq.UnitCellIPEPS(2, 2, tensors)
    psi = np.einsum("abp,bcq,adr,cds->pqrs", *(t.squeeze() for t in tensors))
    psi /= np.linalg.norm(psi)
    exact = []
    for i in range(4):
        u = np.moveaxis(psi, i, 0).reshape(2, 8)
        exact.append(pauli(u @ u.conj().T))
    return cell, np.asarray(exact)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("numpy", "cuda", "rocm"), default="cuda")
    backend = p.parse_args().backend
    cell, exact = plaquette()
    for rank in (1, 2, 4, 8, 16):
        result = gpu_ctm.ctmrg(cell, rank, 4, 0.0, backend=backend)
        densities = [a if backend == "numpy" else a.get() for a in result.densities]
        magicq = np.asarray([pauli(a) for a in densities])
        peer = _yastn_case(cell, rank, 4, backend)()
        row = dict(
            backend=backend,
            rank=rank,
            observed_bond=result.largest_bond,
            error=float(np.max(np.abs(magicq - exact))),
            peer_error=float(np.max(np.abs(peer - exact))),
            spread=float(np.max(np.abs(magicq - peer))),
        )
        print(json.dumps(row, allow_nan=False), flush=True)
        # At rank D^2 the full doubled internal bond fits.
        if rank >= 4:
            np.testing.assert_allclose([magicq, peer], [exact, exact], atol=1e-12, rtol=0)


if __name__ == "__main__":
    main()
