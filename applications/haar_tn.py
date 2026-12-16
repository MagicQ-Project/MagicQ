"""Open-chain Haar circuits, after Turkeshi, Tirrito & Sierant (2025), Fig. 2.
See https://doi.org/10.1038/s41467-025-57704-x, Eqs. (2) to (9).

Use MagicQ for the physical boundary operators. The example implements the
four-replica contraction with NumPy and SciPy in an orthonormal local basis.
Start at the measurement end and reuse identical tensors across chain lengths.
This is a finite chain calculation, without a thermodynamic extrapolation.
"""

from itertools import permutations, product
import argparse
import csv
import sys
import time
import magicq as mq
import numpy as np
from scipy.linalg import svd
from scipy.sparse import csr_matrix


def boundary():
    """The S4 action on a tetrahedron gives irreps of size 1,2,3.

    A qubit has a 14-dimensional on-site permutation space (1+4+9).
    In the double-transposition subgroup, left and right actions are
    diagonal signs. Each leg carries their two pairs of bits.
    """
    vertices = np.array([[x, y, x * y] for x, y in product((-1, 1), repeat=2)])
    frame = np.array([[2, -1, -1], [0, np.sqrt(3), -np.sqrt(3)]]) / np.sqrt(6)
    gates = mq.Circuit(1).x(0).y(0).z(0).gates()
    paulis = [np.eye(2)] + [g.matrix() for g in gates]
    ket = mq.State.zero(1).amplitudes()
    rho = np.outer(ket, ket.conj())

    def overlap(matrix, perm):
        value = 1.0
        remaining = set(range(4))
        while remaining:
            i = min(remaining)
            length = 0
            while i in remaining:
                remaining.remove(i)
                i = perm[i]
                length += 1
            value *= np.trace(np.linalg.matrix_power(matrix, length))
        return value.real

    rows = []
    source = []
    observable = []
    for p in permutations(range(3)):
        mat = np.eye(3)[list(p)]
        for signs in vertices:
            standard = np.diag(signs) @ mat
            perm = np.argmax(vertices @ standard @ vertices.T, axis=0)
            rows.append(
                [np.sqrt(5), *(frame @ mat @ frame.T).ravel(), *(np.sqrt(3) * standard).ravel()]
            )
            source.append(overlap(rho, perm))
            observable.append(sum(overlap(P, perm) for P in paulis) / 2)
    charges = np.array([0] * 5 + [4 * i + j for i in range(1, 4) for j in range(1, 4)])
    return np.array(rows), np.array(source), np.array(observable), charges


u, source, w, Q = boundary()
g = (u @ u.T).round()
# G(4) is the entrywise square of G(2).
wg = np.linalg.inv(g * g)
coef = np.einsum("ap,aq,ab->pqb", u, u, wg, optimize=True).reshape(196, 24)


def coordinates(b):
    v = np.linalg.lstsq(u, b, rcond=None)[0]
    v[abs(v) < 1e-12] = 0
    np.testing.assert_allclose(u @ v, b, atol=1e-12)
    return v


wv = coordinates(w)
initial = coordinates(source)
np.testing.assert_allclose((w * w) @ wg @ (source * source), 4 / 7, atol=1e-14)


def apply(L, R, chi):
    """Apply a two-site Haar twirl and split within the conserved XOR sectors."""
    scale = 0.5
    x, ql, wl = L
    y, qr, wr = R
    x = x.toarray().reshape(14, len(ql), -1)
    y = y.toarray().reshape(14, -1, len(qr))
    nl = len(ql)
    r = len(qr)
    a = u @ (x * wl[None, :, None]).reshape(14, -1)
    b = u @ (y * wr[None, None, :]).reshape(14, -1)
    c = a.reshape(24, nl, -1) @ b.reshape(24, -1, r)
    # Retain the natural output order and gather only symmetry-allowed blocks.
    z = (coef @ c.reshape(24, -1)).reshape(14, 14, nl, r)
    del a, b, c
    q1 = (Q[:, None] ^ ql).ravel()
    q2 = (Q[:, None] ^ qr).ravel()
    pieces = []
    for t in range(16):
        ia = np.flatnonzero(q1 == t)
        ib = np.flatnonzero(q2 == t)
        if ia.size and ib.size:
            m = z[(ia // nl)[:, None], (ib // r)[None, :], (ia % nl)[:, None], (ib % r)[None, :]]
            try:
                U, s, V = svd(m, full_matrices=False)
            except np.linalg.LinAlgError:
                U, s, V = svd(m, full_matrices=False, lapack_driver="gesvd")
            pieces.append((t, ia, ib, U, s, V))
    del z
    if not pieces:
        raise ValueError()
    all_s = np.sort(np.concatenate([p[4] for p in pieces]))[::-1]
    # Keep a near-degenerate multiplet intact at the nominal rank.
    threshold = max(all_s[0] * 1e-13, all_s[min(chi, len(all_s)) - 1] * (1 - 1e-9))
    keep = all_s >= threshold
    k = keep.sum()
    qmid = np.empty(k, dtype=int)
    wm = np.empty(k)
    A = np.zeros((14 * nl, k))
    B = np.zeros((k, 14 * r))
    off = 0
    for t, ia, ib, U, s, V in pieces:
        b = (s >= threshold).sum()
        if b:
            sl = slice(off, off + b)
            qmid[sl] = t
            wm[sl] = np.sqrt(s[:b])
            A[ia, sl] = U[:, :b] * (s[:b] ** scale)
            B[sl, ib] = (s[:b] ** (1 - scale))[:, None] * V[:b]
            off += b
    A = csr_matrix((A.reshape(14, nl, k) / wl[None, :, None]).reshape(14, -1))
    B = csr_matrix((B.reshape(k, 14, r).transpose(1, 0, 2) / wr[None, None, :]).reshape(14, -1))
    return (A, ql, wl), (B, qmid, wm), np.sum(all_s[~keep] ** 2) / np.sum(all_s**2)


def run(sizes, depth, chi, parity):
    """The last layer acts on (0,1) for odd depth or (1,2) for even depth."""
    if any(n < 2 or n % 2 for n in sizes) or chi < 1 or depth < 1:
        raise ValueError("Use even lengths and positive depths and ranks")
    edge = (np.array([0]), np.ones(1))
    data = [(csr_matrix(wv[:, None]), *edge)]
    chains = {n: [0] * n for n in sizes}
    for t in range(1, depth + 1):
        off = (t - 1 + parity) % 2
        cache = {}
        new = []
        loss = 0.0

        def saved(k, cache=cache, new=new, data=data):
            if k not in cache:
                cache[k] = len(new)
                new.append(data[k])
            return cache[k]

        for n, s in chains.items():
            updated = [saved(s[0])] if off else []
            for i in range(off, n - 1, 2):
                key = (s[i], s[i + 1])
                if key not in cache:
                    left, right = data[s[i]], data[s[i + 1]]
                    tail = edge if i == n - 2 else data[s[i + 2]][1:]
                    a, b, e = apply(left, (right[0], *tail), chi)
                    loss = max(loss, e)
                    cache[key] = (len(new), len(new) + 1)
                    new.extend((a, b))
                updated.extend(cache[key])
            if off:
                updated.append(saved(s[-1]))
            chains[n] = updated
        data = new
        if off:
            continue
        # Contract against the zero product state and a conserved permutation.
        # Every exact twirl fixes the latter, so its exact log amplitude is zero.
        # Taking the ratio cancels overall scale drift due to compression.
        maps = []
        for tensor, ql, _ in data:
            both = (np.stack((initial, u[0] / w[0])) @ tensor).reshape(2, len(ql), -1)
            maps.append(both)
        rank = max(len(q) for _, q, _ in data)
        for n, seq in chains.items():
            logs = np.zeros(2)
            vec = np.ones((2, 1, 1))
            for i in seq:
                vec = vec @ maps[i]
                mag = np.linalg.norm(vec, axis=(1, 2))
                vec /= mag[:, None, None]
                logs += np.log(mag)
            if not np.all(vec > 0):
                raise ArithmeticError("Increase the truncation rank")
            haar = (n - 2) * np.log(2) + np.log1p(3.0 * 2.0**-n)
            entropy = logs[1] - logs[0]
            yield (n, t, entropy, haar, haar - entropy, rank, loss, logs[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--sizes", nargs="+", type=int, default=[8, 10, 14, 16, 20, 32, 64, 128, 256, 512, 1024]
    )
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--chi", type=int, default=192)
    ap.add_argument("--parity", type=int, nargs="+", choices=[0, 1], default=[0, 1])
    args = ap.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("n t m2 haar delta max_rank max_local_loss log_scale".split())
    start = time.perf_counter()
    for p in args.parity:
        for row in run(args.sizes, args.depth, args.chi, p):
            out.writerow(row)
            if row[0] == args.sizes[-1]:
                print(
                    f"t={row[1]} delta={row[4]:.10g} elapsed={time.perf_counter() - start:.1f}",
                    file=sys.stderr,
                    flush=True,
                )
                sys.stdout.flush()


if __name__ == "__main__":
    main()
