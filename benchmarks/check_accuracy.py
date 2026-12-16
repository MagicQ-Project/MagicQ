"""Audit the archived 0.5 preview records on a CPU with NumPy and MagicQ installed."""

from pathlib import Path
import json
from statistics import median

import numpy as np

from accuracy_chain_report import summarize
from device_scan import grid, merge
from distributed_rows import combine

BASE = Path(__file__).resolve().parent / "data"
M4, L4, T4 = (BASE / d for d in ("m4_05", "l4_05", "t4_05"))


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(condition, path):
    if not condition:
        raise ValueError(f"Failed benchmark audit: {path}")


def ladder(path, response=False):
    meta, *rows = lines(path)
    require(meta["repeat"] >= 3 and meta["magicq"] == "0.5.0", path)
    ranks = [4, 6, 8, 10, 12, 16] if response else meta["ranks"]
    if response:
        np.testing.assert_allclose(meta["exact"], [0.3214665109074088, 1.4907623410077064])
        require(meta["tolerance"] == [1e-6, 1e-5], path)
    else:
        summary = rows.pop()
        require(not summary["unmatched"] and meta["target"] == 1e-6, path)
    for solver in ("magicq", "yastn"):
        group = [row for row in rows if row["solver"] == solver]
        cost = 0
        result = False
        for i, row in enumerate(group):
            require(not result and row["rank" if response else "chi"] == ranks[i], path)
            if response:
                trials = row["trials"]
                seconds = [s["seconds"] for s in trials]
                values = np.array([s["values"] for s in trials])
                error = np.max(np.abs(values - meta["exact"]), axis=0)
                np.testing.assert_allclose(error, row["error"])
                result = bool(np.all(error <= meta["tolerance"]))
                require(row["passed"] == result and row["sweeps"] == ranks[i], path)
            else:
                seconds = row["seconds"]
                ds = row["distances"]
                require(len(ds) == len(seconds) and np.all(np.isfinite(ds)) and min(ds) >= 0, path)
                result = max(ds) <= meta["target"]
                require(row["accepted"] == result and row["steps"] == ranks[i], path)
            require(
                len(seconds) == meta["repeat"]
                and min(seconds) > 0
                and np.all(np.isfinite(seconds)),
                path,
            )
            require(median(seconds) == row["median_seconds" if response else "median"], path)
            cost += median(seconds)
        require(result, path)
        if not response:
            require(
                summary["accepted"][solver]
                == dict(
                    rank=ranks[i],
                    max_distance=max(ds),
                    median_seconds=median(seconds),
                    cumulative_seconds=cost,
                ),
                path,
            )
        print(path.parent.name, path.stem, solver, ranks[i], f"{median(seconds):.6g} s")


def validate_stress():
    path = T4 / "stress.jsonl"
    rows = lines(path)
    require(
        [(r["n"], r["actual_max_bond"]) for r in rows] == [(128, 128), (256, 256), (96, 512)], path
    )
    for row in rows:
        require(row["peak_torch_bytes"] > 0 and row["actual_max_bond"] == row["bond"], path)
        require(row["device"] == "cuda" and row["total_seconds"] > 0, path)
        if row["n"] == row["bond"]:
            host = read(M4 / f"mps{row['n']}.jsonl")
            for k in ("seed", "bond", "n", "keep", "angle", "filter_amplitude", "dtype"):
                require(host[k] == row[k], path)
            for k in ("value_cpp", "angle_grad_cpp"):
                np.testing.assert_allclose(host[k], row[k], atol=1e-7, rtol=0)
            check_witness(host, path)
        check_witness(row, path)


def check_witness(row, path):
    times = row["forward_backward_ms"]
    require(min(times) > 0 and np.isfinite(times).all() and len(times) >= 3, path)
    require(median(times) == row["median_ms"] and row["dtype"] == "torch.complex128", path)
    require(0 <= row["angle_grad_error"] < 1e-7 and 0 <= row["value_error"] < 1e-7, path)


def main():
    validate_stress()
    for path in [
        M4 / "chain24.jsonl",
        M4 / "chain48.jsonl",
        M4 / "chain96_dmrg.jsonl",
        M4 / "chain128_dmrg.jsonl",
        M4 / "chain96_tdvp.jsonl",
        M4 / "chain24_t3.jsonl",
        L4 / "chain48.jsonl",
    ]:
        require(list(summarize(path)), path)
    for path in [M4 / "ising028.jsonl", M4 / "ising040.jsonl", L4 / "ctm.jsonl"]:
        ladder(path)
    for directory in (M4, T4):
        ladder(directory / "response.jsonl", response=True)
    for directory in (M4, L4, T4):
        for path in directory.glob("*.jsonl"):
            if not path.stem.startswith(("grad", "checkpoint")):
                continue
            data = read(path)
            gradients = np.array([r["gradient"] for r in data.get("trials", [data])])
            require(
                len(data["seconds"]) >= 3 and median(data["seconds"]) == data["median_seconds"],
                path,
            )
            require(np.min(abs(gradients)) > 1e-11, path)
            for diff in data["finite"]:
                error = np.max(abs(gradients - diff["derivative"]))
                np.testing.assert_allclose(error, diff["max_error"], rtol=1e-8, atol=1e-14)
            require(data["finite"][1]["h"] == 1e-5 and data["finite"][1]["max_error"] < 2e-6, path)
    np.testing.assert_allclose(
        read(L4 / "gradcell.jsonl")["gradient"],
        read(L4 / "checkpoint.jsonl")["gradient"],
        atol=1e-11,
        rtol=0,
    )
    require(
        combine([read(L4 / "rank0.json"), read(T4 / "rank1.json")]) == read(T4 / "merged.json"),
        "shards",
    )
    parts = [M4 / "m4scan.json", T4 / "t4scan.json"]
    result = merge(parts)
    require(result == read(T4 / "scan_summary.json"), "scan")
    print(
        "Combined scan window",
        max(read(p)["end"] for p in parts) - min(read(p)["begin"] for p in parts),
    )
    for path in [M4 / "m4full.json", T4 / "t4full.json"]:
        job = read(path)
        rows = np.asarray(job["records"])
        np.testing.assert_array_equal(rows[:, 0], np.arange(8192))
        errors = abs(rows[:, 1:3] - grid(10, 8192)[1]).max(axis=0)
        require(np.all(errors <= [3e-5, 3e-4]), path)
        print(job["chip"], job["end"] - job["begin"], errors)
    print("Matched accuracy, gradient and cross-device audits passed.")


if __name__ == "__main__":
    main()
