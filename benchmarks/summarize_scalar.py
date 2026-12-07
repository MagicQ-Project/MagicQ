"""Verify the raw CPU experiments and summarize timings without selecting the best repeat.

Run from any directory: python3 benchmarks/summarize_scalar.py
Raw timings originate in run_scalar.py. Qiskit SparsePauliOp.from_operator uses
the tensorized decomposition of Hantzko, Binkowski and Gupta, arXiv:2310.13421.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "applications" / "data"
KEY = ["machine", "representation", "n", "threads", "backend"]


def main():
    records = []
    input_hashes = {}
    for suite, n_cells in (("external", 152), ("ablation", 72)):
        for machine in ("amd", "m4"):
            source = DATA / f"cpu03-{machine}-{suite}.csv"
            raw = pd.read_csv(source, float_precision="round_trip")
            if len(raw) != 7*n_cells or raw.duplicated(KEY+["repeat"]).any():
                raise ValueError(f"Unexpected repeat counts in {source}")
            for n, sample in raw.groupby("n"):
                hashes = sample.input_sha256.unique()
                if len(hashes) != 1 or input_hashes.setdefault(n, hashes[0]) != hashes[0]:
                    raise ValueError(f"Input file mismatch at n={n}")
            for (_, n), data in raw.groupby(["representation", "n"]):
                values = data.fourth.to_numpy()
                if not (np.isfinite(values).all() and (values > 0).all() and
                        np.max(np.abs(values / values[0] - 1)) < 1e-9):
                    raise ValueError(f"Fourth-moment mismatch in {source} at n={n}")
            for key, cell in raw.groupby(KEY):
                if sorted(cell.repeat) != list(range(1, 8)) or (cell.seconds <= 0).any():
                    raise ValueError(f"Bad repeat data in {source} at {key}")
                quant = cell.seconds.quantile([0, .25, .5, .75, 1]).to_numpy()
                records.append(dict(zip(KEY, key), suite=suite, repeats=len(cell),
                                    min_s=quant[0], q1_s=quant[1], median_s=quant[2],
                                    q3_s=quant[3], max_s=quant[4],
                                    median_rss_mib=cell.peak_rss_mib.median(),
                                    fourth=cell.fourth.median(),
                                    input_sha256=cell.input_sha256.iloc[0]))
    out = pd.DataFrame(records).sort_values(["suite"]+KEY)
    out.to_csv(DATA / "cpu03-summary.csv", index=False, float_format="%.17g")
    print(f"{len(out)} timing cells, {out.repeats.sum()} repeats, {len(input_hashes)} verified inputs")
    ext = out[(out.suite == "external") & (out.n == 10)]
    for key, g in ext.groupby(["machine", "representation", "threads"]):
        times = g.set_index("backend").median_s
        numpy = times[times.index.str.startswith("numpy")].min()
        print(*key, *(f"{1000*t:.3f}" for t in (times["magicq_scalar"], numpy, times["qiskit_tpd"])),
              "ms (MagicQ, lowest measured NumPy median, Qiskit TPD)")


if __name__ == "__main__":
    main()
