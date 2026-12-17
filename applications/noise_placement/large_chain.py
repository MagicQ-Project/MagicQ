"""Independent size check using the same depth-four causal regions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import long_chain as lc
import simulate as sim

N = 8192
TRAIN = range(73000, 73008)
TEST = range(73100, 73116)
SAMPLE = 64


def main(out):
    out.mkdir(exist_ok=True, parents=True)
    lc.SAMPLE = SAMPLE
    training = [lc.training((N, seed)) for seed in TRAIN]
    p, target = lc.calibrate(training)
    print("Calibration", N, p, target, flush=True)
    sim.write_csv(
        out / "training.csv", ("n", "seed", "constant", "linear", "quadratic", "target"), training
    )
    stats, raw = [], []
    for seed in TEST:
        paired, rows = lc.assess((N, seed, p, seed == TEST.start))
        stats.extend(paired)
        raw.extend(rows)
        print("Test seed", seed, flush=True)
    sim.write_csv(
        out / "per_circuit.csv",
        (
            "n",
            "seed",
            "schedule",
            "sampled",
            "interleaved_only",
            "terminal_only",
            "unresolved",
            "windows",
            "purity_difference",
            "witness_mae_4_6",
            "projection_positive_4_6",
            "sampled_error",
            "slab_drift",
        ),
        stats,
    )
    sim.write_csv(out / "robustness.csv", ("n", "seed", "start", "length", *lc.PATHS), raw)
    index = np.random.default_rng(58113).integers(len(TEST), size=(5000, len(TEST)))
    summary = []
    for model in lc.PATHS[1:]:
        subset = [r for r in stats if r[2] == model]
        rates = np.array([(r[4] + r[5]) / r[3] for r in subset])
        ci = np.percentile(rates[index].mean(axis=1), [2.5, 97.5])
        summary.append(
            (
                N,
                model,
                p if model == "calibrated" else 1 - (1 - lc.P) ** lc.T,
                target,
                *[sum(r[k] for r in subset) for k in range(3, 8)],
                *np.mean([r[8:11] for r in subset], axis=0),
                rates.mean(),
                *ci,
            )
        )
        print(summary[-1])
    sim.write_csv(
        out / "summary.csv",
        (
            "n",
            "schedule",
            "terminal_p",
            "training_target",
            "sampled",
            "interleaved_only",
            "terminal_only",
            "unresolved",
            "windows",
            "purity_difference",
            "witness_mae_4_6",
            "projection_positive_4_6",
            "flip_rate",
            "lower",
            "upper",
        ),
        summary,
    )
    record = {
        "magicq": lc.mq.__version__,
        "numpy": np.__version__,
        "sha256": {
            Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, lc.__file__, sim.__file__)
        },
    }
    (out / "environment.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
