"""Generate paired density-matrix data for the noise-placement study.

All channels use the MagicQ convention p = 1 - attenuation. No measurements
or stochastic quantum trajectories are sampled. The only randomness is in
the circuit ensemble. See README.md for the calibration protocol.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import magicq as mq
import numpy as np

N = 8
DEPTHS = (2, 4, 6)
CHANNELS = ("depolarize", "dephase")
RATES = (0.04, 0.09)
COHORT = {"train": (54000, 16), "pilot": (55000, 8), "test": (56000, 64)}
FIELDNAMES = (
    "channel",
    "p",
    "seed",
    "depth",
    "path",
    "start",
    "length",
    "purity",
    "fourth",
    "w2",
    "filtered",
    "success",
    "margin",
    "robustness",
)


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def layers(seed, case="primary"):
    """Open chain. Site and bond choices use independent PCG64 draws."""
    rng = np.random.Generator(np.random.PCG64(seed))
    for t in range(max(DEPTHS)):
        layer = mq.Circuit(N)
        for site in range(N):
            angle = math.pi / (2 if case == "clifford" else 4)
            layer.rz(site, angle if rng.integers(2) else -angle)
            if rng.integers(2) and case != "local":
                layer.h(site)
        for j in range(t % 2, N - 1, 2):
            shift = int(rng.integers(2))
            if case != "local":
                layer.cnot(j + shift, j + 1 - shift)
        yield layer


def noisy(rho, channel, p):
    apply = getattr(rho, channel)
    for site in range(rho.qubits()):
        apply(site, p)
    return rho


def trajectories(seed, channel, p, case="primary"):
    ideal = mq.Density.pure(mq.State.plus(N))
    real = ideal.copy()
    for t, layer in enumerate(layers(seed, case), start=1):
        layer.apply(ideal)
        layer.apply(real)
        noisy(real, channel, p)
        if t in DEPTHS:
            yield t, ideal, real


def coefficients(block, channel):
    """Purity polynomial in the squared terminal attenuation of two sites."""
    r = mq.PauliDensity.from_density(block).coefficients()
    damped = (1, 2, 3) if channel == "depolarize" else (1, 2)
    powers = [int(i % 4 in damped) + int(i // 4 in damped) for i in range(16)]
    return np.bincount(powers, weights=r * r / 4, minlength=3)


def calibrate(job):
    channel, p, seed = job
    results = []
    for t, ideal, real in trajectories(seed, channel, p):
        for i in range(N - 1):
            pair = [i, i + 1]
            a = coefficients(ideal.reduced(pair), channel)
            target = real.reduced(pair).purity()
            direct = noisy(ideal.reduced(pair), channel, p).purity()
            check(
                abs(np.polynomial.polynomial.polyval((1 - p) ** 2, a) - direct) < 1e-12,
                "terminal purity polynomial mismatch",
            )
            results.append((channel, p, t, seed, i, *a, target))
    return results


def fit(rows):
    out = {}
    for channel, p, t in product(CHANNELS, RATES, DEPTHS):
        selected = [row[5:] for row in rows if row[:3] == (channel, p, t)]
        a, b, c, target = np.mean(selected, axis=0)
        check(b + c > 1e-12, "terminal purity unidentifiable")
        # Mean purity a + b x + c x^2 is increasing for x = (1-p_end)^2.
        lo, hi = 0.0, 1.0
        for _ in range(55):
            x = 0.5 * (lo + hi)
            if a + x * (b + c * x) < target:
                lo = x
            else:
                hi = x
        x = (lo + hi) / 2
        residual = a + x * (b + c * x) - target
        status = "matched" if abs(residual) < 1e-12 else "unmatched"
        out[channel, p, t] = (1 - math.sqrt(x), target, residual, status)
    return out


def project(matrix):
    """Unnormalized margin of the even-parity repetition-code projection."""
    u, v = matrix[0, 0].real, matrix[-1, -1].real
    z = matrix[0, -1]
    return u + v, 2 * (abs(z.real) + abs(z.imag) - min(u, v))


def measures(block, m=None):
    direct = mq.moments(block)
    if m is None:
        m = direct
    check(
        abs(direct.purity - m.purity) < 1e-10
        and abs(direct.fourth_moment - m.fourth_moment) < 1e-10,
        "subsystem moment mismatch",
    )
    w = mq.mixed_witnesses(block, [2.0])[0]
    check(abs(m.witness2 - w.witness) < 1e-10, "witness inconsistency")
    filtered = w.filtered_witness if m.purity * block.dimension() - 1 > 1e-12 else None
    success, margin = project(block.elements())
    rom = mq.robustness(block) if block.qubits() <= 3 else None
    if rom is not None and rom <= 1 + 1e-10:
        check(max(m.witness2, filtered or 0.0, margin) < 1e-8, "witness LP conflict")
    return m.purity, m.fourth_moment, m.witness2, filtered, success, margin, rom


def experiment(job):
    channel, p, seed, fits = job
    rows = []
    for t, ideal, real in trajectories(seed, channel, p):
        end_p = fits[channel, p, t][0]
        states = {
            "interleaved": real,
            "cumulative": noisy(ideal.copy(), channel, 1 - (1 - p) ** t),
            "calibrated": noisy(ideal.copy(), channel, end_p),
        }
        terminal = mq._core.support_moments(ideal) if channel == "depolarize" else None
        for path, state in states.items():
            if path == "interleaved" or terminal is None:
                values = mq._core.subsystem_moments(state)
            else:
                prob = end_p if path == "calibrated" else 1 - (1 - p) ** t
                values = terminal.moments([prob] * N)
            for start in range(N):
                for length in range(1, N - start + 1):
                    block = state.reduced(list(range(start, start + length)))
                    mask = ((1 << length) - 1) << start
                    rows.append(
                        (channel, p, seed, t, path, start, length, *measures(block, values[mask]))
                    )
    return rows


def controls(job):
    channel, case, seed = job
    p = 0.0 if case == "zero" else 0.04
    rows = []
    for t, ideal, real in trajectories(seed, channel, p, case):
        direct = noisy(ideal.copy(), channel, 1 - (1 - p) ** t)
        distance = float(np.max(abs(real.elements() - direct.elements())))
        if case in ("local", "zero"):
            check(distance < 1e-12, "commuting/noiseless control failed")
        peak_rom = 1.0
        peak_witness = -math.inf
        if case == "clifford":
            for state in (real, direct):
                for i in range(N):
                    for j in range(i + 1, N + 1):
                        metric = measures(state.reduced(list(range(i, j))))
                        peak_rom = max(peak_rom, metric[6] or 1.0)
                        peak_witness = max(
                            peak_witness, metric[2], metric[3] or -math.inf, metric[5]
                        )
            check(peak_rom < 1 + 1e-8 and peak_witness < 1e-8, "Clifford control failed")
        rows.append(
            (
                channel,
                case,
                seed,
                t,
                distance,
                peak_rom if case == "clifford" else None,
                peak_witness if case == "clifford" else None,
            )
        )
    return rows


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def seeds(label):
    start, count = COHORT[label]
    return range(start, start + count)


def run(out, split, workers):
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = product(CHANNELS, RATES, seeds("train"))
        calibration = [row for batch in pool.map(calibrate, jobs) for row in batch]
        write_csv(
            out / "training.csv",
            ("channel", "p", "depth", "seed", "start", "constant", "linear", "quadratic", "target"),
            calibration,
        )
        fits = fit(calibration)
        write_csv(
            out / "calibration.csv",
            ("channel", "p", "depth", "terminal_p", "target", "residual", "status"),
            [(*k, *v) for k, v in fits.items()],
        )
        cases = product(CHANNELS, ("zero", "clifford", "local"), range(57000, 57002))
        checks = [row for batch in pool.map(controls, cases) for row in batch]
        write_csv(
            out / "controls.csv",
            ("channel", "control", "seed", "depth", "entry_error", "max_rom", "max_witness"),
            checks,
        )
        jobs = product(CHANNELS, RATES, seeds(split), (fits,))
        filename = out / "intervals.csv.gz"
        with gzip.open(filename, "wt", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(FIELDNAMES)
            for i, batch in enumerate(pool.map(experiment, jobs), start=1):
                writer.writerows(batch)
                if i % 8 == 0:
                    print(
                        f"{split} {i}/{len(CHANNELS) * len(RATES) * len(seeds(split))}", flush=True
                    )
    metadata = dict(
        split=split,
        n=N,
        depths=DEPTHS,
        rates=RATES,
        train=COHORT["train"],
        held_out=COHORT[split],
        channels=CHANNELS,
        magicq=mq.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        os=platform.system(),
        machine=platform.machine(),
        seed_generator="PCG64",
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        intervals_csv_sha256=hashlib.sha256(gzip.decompress(filename.read_bytes())).hexdigest(),
    )
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("pilot", "test"), default="pilot")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.output, args.split, args.workers)
