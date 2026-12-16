"""Validate complete accuracy_chain.py runs and tabulate independently matched solves."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def gpu_pair(header, rows):
    """Reject unlabeled, mixed-device or incomplete GPU comparisons."""
    backend = header["backend"]
    names = [f"quimb_{backend}_cupy", f"magicq_{backend}"]
    if (
        backend not in ("cuda", "rocm")
        or header["native"]
        or header["task"] != "dmrg"
        or header["dmrg_dtype"] not in ("float64", "complex128")
        or not all(0 < header[key] < math.inf for key in ("local", "energy"))
        or len(rows) < 2
        or any(r["task"] != "dmrg" for r in rows)
        or any(r.get("solver") not in names for r in rows[1:-1])
    ):
        raise ValueError("Invalid GPU comparison setup")
    meta = rows[0]
    if (
        not all(meta.get(key) for key in ("device", "cupy", "quimb", "runtime"))
        or meta.get("device_id", -1) < 0
        or meta.get("peer") != "quimb.DMRG2 + CuPy eigsh/eigh"
        or meta.get("dtype") != header["dmrg_dtype"]
        or meta.get("krylov") != 32
        or meta.get("local_cycles") != 4
        or meta.get("peer_dense_limit") != 128
        or meta.get("tolerance") != 1e-10
        or meta.get("cutoff") != 1e-12
    ):
        raise ValueError("Missing or inconsistent GPU metadata")
    for r in rows[1:-1]:
        updates = 2 * (header["sites"] - 1) * r["count"]
        if r["actual_count"] != r["count"] or r.get("gpu_updates") != updates:
            raise ValueError("Incomplete GPU updates")
        if r["solver"] == names[0]:
            iterative = r.get("peer_krylov", -1)
            actions = r.get("peer_matvecs", -1)
            k = meta["krylov"]
            if not (
                0 <= iterative <= updates and k * iterative <= actions <= (4 * k - 3) * iterative
            ):
                raise ValueError("Missing or inconsistent device contractions")
    return names


def summarize(path):
    """Reject unpaired or incomplete data. Return one row per task and solver."""
    header, *rows = [json.loads(line) for line in path.read_text().splitlines()]
    if header["repeat"] < 3 or not 0 <= header["ed_max_abs"] <= 1e-12:
        raise ValueError("Need at least three measured runs and a passing dense oracle")
    tasks = ("dmrg", "tdvp") if header["task"] == "both" else (header["task"],)
    for task in tasks:
        name = "quimb_cpu" if task == "dmrg" else "tenpy_cpu"
        methods = [name, "magicq_numpy"]
        if header["native"]:
            methods.append("magicq_cpp_cpu")
        if header["backend"] != "numpy":
            methods.append("magicq_" + header["backend"])
        if header.get("gpu_peer"):
            methods = gpu_pair(header, rows)
        summaries = [r for r in rows if r["task"] == task and "results" in r]
        if (
            len(summaries) != 1
            or not summaries[0]["matched"]
            or set(summaries[0]["results"]) != set(methods)
        ):
            raise ValueError(f"{path} has no complete {task} comparison")
        for method in methods:
            samples = [r for r in rows if r["task"] == task and r.get("solver") == method]
            cost = 0
            for cap, count in header[task]:
                group, samples = samples[: header["repeat"] + 1], samples[header["repeat"] + 1 :]
                if [r["rep"] for r in group] != list(range(header["repeat"] + 1)):
                    raise ValueError("Missing or duplicate repetitions")
                for r in group:
                    if (
                        [r["cap"], r["count"]] != [cap, count]
                        or not 1 <= r["bond"] <= cap
                        or not 1 <= r["actual_count"] <= count
                        or not 0 < r["seconds"] < math.inf
                        or not 0 <= r["trace_distance"] <= 1 + 1e-10
                    ):
                        raise ValueError("Invalid measurement")
                    e = r["energy_error_per_site"]
                    if task == "dmrg" and not 0 <= e < math.inf:
                        raise ValueError("Invalid energy error")
                    ok = r["trace_distance"] <= header["local"] and (
                        task == "tdvp" or e <= header["energy"]
                    )
                    if ok != r["passed"]:
                        raise ValueError("Pass flag disagrees with measured errors")
                times = [r["seconds"] for r in group[1:]]
                cost += median(times)
                if all(r["passed"] for r in group):
                    break
            else:
                raise ValueError("No passing configuration")
            claimed = summaries[0]["results"][method]
            summary = dict(
                cap=cap,
                count=count,
                median_seconds=median(times),
                min_seconds=min(times),
                max_seconds=max(times),
                search_seconds=cost,
            )
            if samples or claimed != summary:
                raise ValueError("Inconsistent timing summary or extra measurements")
            err = max(r["trace_distance"] for r in group)
            energy = (
                format(max(r["energy_error_per_site"] for r in group), ".3g")
                if task == "dmrg"
                else "—"
            )
            label = "DMRG" if task == "dmrg" else f"TDVP ({header['time']:g})"
            if header.get("gpu_peer"):
                label += " " + header["dmrg_dtype"]
            yield (
                f"| {header['sites']} | {label} | {method} | {cap} | {count} | {energy} | "
                f"{err:.3g} | {median(times):.4g} | {min(times):.4g}–{max(times):.4g} | {cost:.4g} |"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    files = p.parse_args().runs
    lines = [line for path in files for line in summarize(path)]
    print(
        "| N | Task | Solver | Cap | Count | Energy/site error | Distance | Median | Range | Search |"
    )
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
