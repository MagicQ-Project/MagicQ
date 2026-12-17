"""Check the archived comparisons and print input-paired medians. No optional dependencies."""

import csv
import hashlib
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data" / "regions"


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(None in r or None in r.values() for r in rows):
        raise ValueError(f"Empty or malformed archive {path}")
    return rows


def finite(x):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite measurement {x}")
    return x


def checked_error(e):
    e = finite(e)
    if not 0 <= e <= 1e-10:
        raise ValueError(f"Numerical disagreement {e:g}")
    return e


def summarize(rows, name, keys, new, reference, error, repeats, population):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        label = tuple(row[k] for k in keys.split())
        key = int(row["seed"])
        repeat = int(row.get("repeat", row.get("rep", 1)))
        ours, baseline = finite(row[new]), finite(row[reference])
        if min(ours, baseline) <= 0 or repeat in groups[label][key]:
            raise ValueError(f"Invalid time or duplicate {name} {label} {key} {repeat}")
        if "rows" in row:
            n, width = int(row["n"]), int(row["max_length"])
            if int(row["rows"]) != n * width - width * (width - 1) // 2:
                raise ValueError(f"Unexpected interval count {label}")
        if "err_direct" in row:
            checked_error(row["err_direct"])
            if int(row["direct_checks"]) != 9:
                raise ValueError("Incomplete local validation")
        groups[label][key][repeat] = ours, baseline, checked_error(row[error])
    for label, inputs in groups.items():
        p = population(label)
        if set(inputs) != set(p):
            raise ValueError(f"Missing or unexpected inputs in {name} {label}")
        a, b, err = [], [], []
        for seed, trials in inputs.items():
            if set(trials) != set(repeats(label)):
                raise ValueError(f"Unexpected repeats for {name} {label} {seed}")
            x, y, e = zip(*trials.values())
            a.append(stats.median(x))
            b.append(stats.median(y))
            err.append(max(e))
        ratio = [y / x for x, y in zip(a, b)]
        yield [
            name,
            "/".join(label),
            len(a),
            stats.median(a),
            stats.median(b),
            stats.median(ratio),
            min(ratio),
            max(ratio),
            max(err),
        ]


def gpu_pairs():
    base = ROOT / "l4"

    def keyed(file):
        result = {}
        for row in read(base / file):
            key = tuple(int(row[k]) for k in ("n", "seed", "repeat"))
            if key in result:
                raise ValueError(f"Duplicate input {file} {key}")
            result[key] = row
        return result

    a, b = keyed("gpu-magicq.csv"), keyed("gpu-hadamag.csv")
    wanted = {
        (n, s, r)
        for n in (8, 10, 12, 14, 16, 17, 18)
        for s in range(5)
        for r in range(4 if n <= 16 else 2)
    }
    if set(a) != wanted or set(b) != wanted:
        raise ValueError("Mismatched GPU input archive")
    for key in sorted(a):
        x, y = a[key], b[key]
        e = checked_error(abs(finite(x["sre2"]) - finite(y["sre2"])))
        if key[2] > 0:
            yield dict(x, hadamag_s=y["seconds"], error=e)


def check_archive():
    # Hash both the list of numerical files and their data, normalizing CRLF
    # for worktrees configured with automatic Git line ending conversion.
    files = {
        p.relative_to(ROOT).as_posix(): p
        for p in ROOT.rglob("*")
        if p.suffix in {".csv", ".jsonl", ".sha256"}
    }
    expected = {}
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ", 1)
        if path in expected:
            raise ValueError(f"Duplicate archive file {path}")
        expected[path] = digest
    actual = {
        k: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for k, f in files.items()
    }
    if actual != expected:
        raise ValueError(
            "Archive files missing or changed: "
            + str(
                sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
            )
        )

    gpu = ROOT / "l4"
    large = read(gpu / "stress.csv")
    peer = read(gpu / "stress-hada.csv")
    if len(large) != 2 or len(peer) != 2:
        raise ValueError("Missing GPU scale checks")
    for n, row, ref in zip((19, 20), large, peer):
        if (int(row["n"]), int(row["seed"]), int(ref["n"]), int(ref["seed"])) != (
            n,
            70000 + 100 * n,
            n,
            0,
        ):
            raise ValueError("Mismatched stress input")
        checked_error(abs(finite(row["sre2"]) - finite(ref["sre2"])))
    (scale,) = read(ROOT / "apple" / "scale.csv")
    checked_error(scale["err_prefix"])
    checked_error(scale["err_direct"])
    with (gpu / "xxz-l4.jsonl").open() as f:
        runs = [json.loads(line) for line in f if line.strip()]
    if not runs[-1]["matched"] or runs[0]["sites"] != 96:
        raise ValueError("No matched XXZ solution")
    for solver in ("magicq_cuda", "quimb_cuda_cupy"):
        samples = [r for r in runs if r.get("solver") == solver]
        if sorted(r["rep"] for r in samples) != [0, 1, 2, 3]:
            raise ValueError("Unexpected DMRG repetitions")
        for row in samples:
            if not (
                row["bond"] == 64
                and row["actual_count"] == 6
                and abs(finite(row["energy_error_per_site"])) < 1e-8
                and 0 <= finite(row["trace_distance"]) < 2e-6
            ):
                raise ValueError("Unmatched DMRG thresholds")
    check_oracles()


def check_oracles():
    rows = read(ROOT / "l4" / "device-masks.csv")
    observed = set()
    for r in rows:
        n, profile = int(r["n"]), int(r["profile"])
        if int(r["masks"]) != 1 << n:
            raise ValueError(f"Missing CUDA mask for {n}")
        checked_error(r["max_abs_error"])
        observed.add((r["kind"], n, r["seed"], profile))
    expected = {
        (kind, n, str(seed), k)
        for kind, sizes in (("mixed", [4, 8, 10]), ("pure", [4, 8, 12, 14, 16]))
        for n in sizes
        for seed in range(8400, 8405)
        for k in (0, 1)
    }
    expected.update(("encoded", n, "", k) for n in (10, 16, 20) for k in (0, 1))
    if len(rows) != len(expected) or observed != expected:
        raise ValueError("Incomplete CUDA subsystem check")
    cpu = read(ROOT / "epyc" / "encoded.csv")
    if sorted((int(r["n"]), int(r["profile"])) for r in cpu) != [
        (n, k) for n in (10, 20) for k in (0, 1)
    ]:
        raise ValueError("Incomplete CPU subsystem check")
    for r in cpu:
        if int(r["masks"]) != 1 << int(r["n"]):
            raise ValueError("Missing CPU mask")
        checked_error(r["max_abs_error"])
        (peer,) = [
            a
            for a in rows
            if a["kind"] == "encoded" and (a["profile"], a["n"]) == (r["profile"], r["n"])
        ]
        for key in ("global_purity", "global_fourth"):
            checked_error(abs(finite(r[key]) - finite(peer[key])))


def check_noise_study():
    """Recover counts from individual paired records without importing MagicQ."""
    root = ROOT.parents[2] / "applications/noise_placement/results/stream"
    n, runs = 65536, set(range(74100, 74132))
    training = read(root / "training.csv")
    if sorted(int(r["seed"]) for r in training) != list(range(74000, 74016)):
        raise ValueError("Missing calibration circuits")
    counts = defaultdict(Counter)
    starts = defaultdict(set)
    paths = ("cumulative", "calibrated")
    for row in read(root / "robustness.csv"):
        seed, length, start = (int(row[k]) for k in ("seed", "length", "start"))
        group = starts[seed, length]
        if int(row["n"]) != n or not 0 <= start <= n - length or start in group:
            raise ValueError("Invalid or duplicate robustness sample")
        group.add(start)
        for path in paths:
            a, b = (finite(row[k]) for k in ("interleaved", path))
            c = counts[seed, path]
            if min(a, b) < 1 - 1e-9:
                raise ValueError("Invalid robustness")
            c["sampled"] += 1
            if 1 + 1e-10 < a <= 1 + 1e-6 or 1 + 1e-10 < b <= 1 + 1e-6:
                c["unresolved"] += 1
            elif a > 1 + 1e-6 and b <= 1 + 1e-10:
                c["interleaved_only"] += 1
            elif b > 1 + 1e-6 and a <= 1 + 1e-10:
                c["terminal_only"] += 1
    if {k: len(v) for k, v in starts.items()} != {(s, k): 64 for s in runs for k in (1, 2, 3)}:
        raise ValueError("Incomplete sample of short intervals")
    per = read(root / "per_circuit.csv")
    summary = read(root / "summary.csv")
    if sorted((int(r["seed"]), r["schedule"]) for r in per) != sorted(counts):
        raise ValueError("Unexpected held-out circuit list")
    if sorted(r["schedule"] for r in summary) != sorted(paths):
        raise ValueError("Missing terminal schedule")
    fields = ("sampled", "interleaved_only", "terminal_only", "unresolved", "windows")
    for r in per:
        c = counts[int(r["seed"]), r["schedule"]]
        c["windows"] = 6 * n - 15
        if any(c[k] != int(r[k]) for k in fields):
            raise ValueError("Inconsistent circuit counts")
        checked_error(r["sampled_error"])
        if int(r["seed"]) == min(runs) or r["slab_drift"]:
            checked_error(r["slab_drift"])
    for r in summary:
        path = r["schedule"]
        total = sum((counts[s, path] for s in runs), Counter())
        if any(total[k] != int(r[k]) for k in fields):
            raise ValueError("Inconsistent aggregate counts")
        flips = total["interleaved_only"] + total["terminal_only"]
        checked_error(abs(flips / total["sampled"] - finite(r["flip_rate"])))
        mean = stats.mean(finite(t["purity_difference"]) for t in per if t["schedule"] == path)
        checked_error(abs(mean - finite(r["purity_difference"])))
        if path == "calibrated":
            x = (1 - finite(r["terminal_p"])) ** 2
            checked_error(
                abs(
                    stats.mean(
                        finite(t["constant"])
                        + x * (finite(t["linear"]) + x * finite(t["quadratic"]))
                        - finite(t["target"])
                        for t in training
                    )
                )
            )
    with (root / "independent_all.txt").open() as f:
        records = list(csv.DictReader(f, delimiter=" "))
    if sorted(int(r["seed"]) for r in records) != sorted(runs):
        raise ValueError("Missing independent check")
    for r in records:
        if (
            int(r["lp_count"]) != 576
            or int(r["probes"]) != 45
            or int(r["magic_disagreements"])
            or int(r["free_disagreements"])
            or not 0 <= finite(r["max_lp_error"]) <= 1e-9
            or not 0 <= finite(r["max_probe_error"]) <= 1e-9
        ):
            raise ValueError("Independent check failed")


def report():
    base = ROOT / "apple"

    def three(label):
        return (1, 2, 3)

    def seeds(label):
        return range(9340, 9345)

    yield from summarize(
        read(base / "dense.csv"),
        "M4 dense",
        "kind n",
        "paired_s",
        "full_s",
        "max_abs_error",
        three,
        seeds,
    )
    yield from summarize(
        read(base / "scan.csv"),
        "M4 noise",
        "n profiles",
        "cached_s",
        "explicit_s",
        "max_abs_error",
        lambda k: [1],
        seeds,
    )
    adapter = read(base / "qiskit.csv")
    for row in adapter:
        expected_raw = (row["profiles"], row["repeat"]) == ("100", "3")
        if (
            bool(row["raw_array_s"]) != expected_raw
            or (expected_raw and finite(row["raw_array_s"]) <= 0)
            or finite(row["list_s"]) <= 0
        ):
            raise ValueError("Missing or invalid diagnostic timing")
    yield from summarize(
        adapter,
        "M4 Qiskit adapter",
        "n profiles",
        "magicq_s",
        "adapter_s",
        "max_abs_error",
        three,
        lambda k: range(9670, 9675),
    )
    peer = [row for f in sorted(base.glob("quimb*.csv")) for row in read(f)]
    yield from summarize(
        peer,
        "M4 quimb",
        "bond n max_length",
        "magicq_array_s",
        "quimb_s",
        "max_abs_error",
        three,
        lambda k: range(9430, 9435),
    )
    pure = [r for f in sorted((base / "hada").glob("timings*.csv")) for r in read(f)]
    yield from summarize(
        pure,
        "M4 HadaMAG",
        "n",
        "magicq_s",
        "hadamag_s",
        "abs_error_bits",
        lambda k: [1] if int(k[0]) == 16 else three(k),
        lambda k: range(9510, 9515),
    )
    yield from summarize(
        gpu_pairs(),
        "L4 HadaMAG",
        "n",
        "seconds",
        "hadamag_s",
        "error",
        lambda k: three(k) if int(k[0]) <= 16 else [1],
        lambda k: range(5),
    )
    for backend in ("cupy", "numpy"):
        rows = [
            row for depth in (2, 4) for row in read(ROOT / "l4" / f"blocks-{backend}-{depth}.csv")
        ]
        if any(r["backend"] != backend or r["magicq"] != "0.8.0" for r in rows):
            raise ValueError("Unexpected Colab adapter or package")
        yield from summarize(
            rows,
            f"Colab CPU vs quimb+{backend}",
            "bond n max_length",
            "magicq_array_s",
            "quimb_s",
            "max_abs_error",
            three,
            lambda k: range(9430, 9435),
        )
    base = ROOT / "epyc"
    for f in sorted(base.glob("chain*.csv")):
        yield from summarize(
            read(f),
            "EPYC intervals",
            "bond n max_length depth",
            "moments_s",
            "prefix_s",
            "err_prefix",
            lambda k: range(
                3
                if int(k[1]) <= 64 or (k[3] == "2" and int(k[1]) <= 1024 and int(k[2]) < 256)
                else 1
            ),
            lambda k: range(1941, 1946),
        )
    for f in sorted(base.glob("dense*.csv")):
        yield from summarize(
            read(f),
            "EPYC dense",
            "kind n threads",
            "paired_s",
            "full_s",
            "max_abs_error",
            lambda k: (
                [1] if k[2] == "64" or int(k[1]) >= 17 else [1, 2] if k[1] == "16" else three(k)
            ),
            lambda k: [1941] if k[2] == "32" else range(1941, 1946),
        )


if __name__ == "__main__":
    import sys

    check_archive()
    check_noise_study()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "task",
            "parameters",
            "inputs",
            "magicq_s",
            "reference_s",
            "paired_ratio",
            "ratio_min",
            "ratio_max",
            "max_abs_error",
        ]
    )
    for row in report():
        writer.writerow([f"{v:.9g}" if isinstance(v, float) else v for v in row])
