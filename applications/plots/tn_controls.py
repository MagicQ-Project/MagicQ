"""Recompute independent controls for the phase and periodic-Ising laboratories.

Run from the repository root with python3 applications/plots/tn_controls.py BUILD [--jobs N].
All quantum computations are carried out by the C++ executable magicq_tn_control.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import StringIO
import math
from pathlib import Path
import subprocess
import tempfile

DATA = Path(__file__).resolve().parents[1] / "data"


def write_csv(name, records):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=DATA,
                                     suffix=".part", delete=False) as output:
        writer = csv.DictWriter(output, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    completed = Path(output.name)
    completed.chmod(0o644)
    completed.replace(DATA/name)


def run(program, args):
    output = subprocess.run([str(program), *map(str, args)], check=True,
                            capture_output=True, text=True).stdout
    return list(csv.DictReader(StringIO(output)))


def binomial_check(histogram):
    first = histogram[0]
    n, shots = int(first["n"]), int(first["shots"])
    # Predeclared symmetric tails at approximately three standard deviations.
    radius = math.isqrt(9 * n) // 2
    lo, hi = n//2 - radius, n//2 + radius
    observed, expected = [0] * (hi-lo+1), [0.] * (hi-lo+1)
    for row in histogram:
        k = int(row["k"])
        j = min(hi, max(lo, k)) - lo
        observed[j] += int(row["count"])
        expected[j] += shots * float(row["probability"])
    if sum(observed) != shots or abs(sum(expected)-shots) > 1e-8 or min(expected) < 5:
        raise ValueError("misnormalised or sparse predeclared bins")
    statistic = sum((o-e)**2 / e for o, e in zip(observed, expected))
    df = len(expected)-1   # no parameters fitted; the bins give an even number of degrees of freedom
    x = statistic/2
    term = math.exp(-x)
    p_value = term
    for j in range(1, df//2):
        term *= x/j
        p_value += term
    return {key: first[key] for key in ("n","crossing_pairs","centre_bond","discarded","shots","seed")} | {
        "lower_tail_through":lo, "upper_tail_from":hi, "min_expected_count":min(expected),
        "pearson_chi2":statistic, "df":df, "asymptotic_p":p_value,
        "max_integer_residual":first["max_roundoff"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    program = (args.build/"magicq_tn_control").resolve()
    with (DATA/"tn-ising03.csv").open() as f:
        field_rows = [row for row in csv.DictReader(f) if int(row["n"]) == 14]
    if not field_rows:
        raise ValueError("the source N=14 Ising grid is missing")
    ising = [["ising", row["n"], row["parameter"], row["cap"], row["cutoff"], row["seed"]]
             for row in field_rows]
    phase = [["phase",60,6,10000,21032], ["phase",60,7,10000,21033],
             ["phase",80,7,10000,21034]]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        def calculate(parameters):
            return run(program, parameters)
        histograms = list(pool.map(calculate, phase))
        write_csv("tn-phase-binomial03.csv", [row for grid in histograms for row in grid])
        write_csv("tn-phase-binomial-summary03.csv", [binomial_check(grid) for grid in histograms])
        controls = []
        for grid in pool.map(calculate, ising):
            if len(grid) != 1:
                raise ValueError("expected one ground-state check per field")
            controls.extend(grid)
        write_csv("tn-ising-control03.csv", controls)


if __name__ == "__main__":
    main()
