"""Check and summarize matched GPU records. Reject incomplete or failed runs."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

MIB = 2**20


def require(value, message):
    if not value:
        raise ValueError(message)


def number(x):
    return math.isfinite(x) and x > 0


def validate_kernel(rows):
    require(len(rows) == 2, "Expected both precision records")
    require(
        len({(r["bond"], r["channels"], r["iters"], r["device"]) for r in rows}) == 1,
        "Inconsistent devices or problem sizes",
    )
    require({r["scalar_type"] for r in rows} == {"float64", "complex128"}, "Missing dtype")
    for r in rows:
        peers = {"previous", "current", "quimb"}
        require(set(r["seconds_per_action"]) == peers, "Missing method")
        require(r["repeat"] >= 3 and 0 <= r["relative_error"] < 1e-11, "Reference disagreement")
        require(0 <= r["peer_error"] < 1e-11, "Peer disagreement")
        for key in sorted(peers):
            t = r["seconds_per_action"][key]
            peak = r["peak_incremental_bytes"][key]
            require(len(t) == r["repeat"] and all(map(number, t)), "Incomplete timings")
            require(number(peak) and median(t) == r["median_seconds"][key], "Invalid statistics")
            print(
                f"{r['bond']} {r['scalar_type']} {key} {1e3 * median(t):.4g} ms {peak / MIB:.2f} MiB"
            )


def validate_pair(rows):
    require(len(rows) == 2, "Expected both precisions")
    keys = (
        "device",
        "backend",
        "bond",
        "channels",
        "repeat",
        "iters",
        "center_words",
        "magicq",
        "quimb_version",
        "array_version",
    )
    a, b = rows
    require(all(a[k] == b[k] for k in keys), "Inconsistent measurement controls")
    require({r["scalar_type"] for r in rows} == {"float64", "complex128"}, "Missing dtype")
    require(a["repeat"] >= 3 and min(a["iters"], a["bond"]) > 0, "Insufficient trials")
    require(len(a["center_words"]) == a["channels"], "Missing channel")
    methods = {"projected", "factored", "quimb"}
    for r in rows:
        require(set(r["relative_error"]) == methods - {"projected"}, "Missing comparison")
        require(all(0 <= x < 1e-11 for x in r["relative_error"].values()), "Action mismatch")
        require(set(r["seconds_per_action"]) == methods, "Missing method")
        for key in sorted(methods):
            t = r["seconds_per_action"][key]
            peak = r["peak_incremental_bytes"][key]
            require(len(t) == r["repeat"] and all(map(number, t)), "Incomplete timings")
            require(number(peak) and median(t) == r["median_seconds"][key], "Invalid statistics")
            if key != "factored":
                ratio = median(t) / r["median_seconds"]["factored"]
                require(ratio == r[key + "_over_factored"], "Inconsistent ratio")
            print(
                f"{r['bond']} {r['scalar_type']} {key} {1e3 * median(t):.4g} ms {peak / MIB:.2f} MiB"
            )


def validate_state(d, rank, energy):
    require(d["final_center_bond"] == rank, "Incorrect center rank")
    require(abs(d["energy"] - energy) < 1e-9, "Wrong energy")
    require(0 <= d["energy_error"] < 1e-9 and 0 <= d["residual"] < 1e-8, "Residual")
    require(abs(d["norm"] - 1) < 1e-9 and 0 <= d["state_distance"] < 1e-8, "Wrong state")
    require(abs(d["fidelity"] - 1) < 1e-9, "Wrong fidelity")
    bound = 1 / math.sqrt(rank) - d["state_distance"]
    require(bound > 0 and bound == d["min_schmidt_lower_bound"], "Rank not certified")


def validate_dmrg(rows, *, functional=False):
    require(len(rows) >= 3, "Need header, solve and summary")
    header, *data, final = rows
    profile = data.pop() if "pool_peak_bytes" in data[-1] else None
    require(data and (functional or profile is not None), "Missing solve or profile")
    n, m = header["required_rank"], header["pairs"]
    controls, initial = header["controls"], header["initial"]
    sweeps = controls["sweeps"]
    require(controls["max_bond"] == n == 2**m, "Wrong target")
    require(sweeps > 0 and not controls["early_stop"], "Need complete sweeps")
    require(
        controls["backend"] in ("cuda", "rocm")
        or (functional and profile is None and controls["backend"] == "numpy"),
        "Need GPU measurements",
    )
    require(header["case"] == "nested-xx-zz" and header["exact_energy"] == -2 * m, "Wrong model")
    xx = 2 * 0.96 * 0.28 if header["real_seed"] else 0.0
    require(initial["final_center_bond"] == n // 2, "Unexpected start")
    require(abs(initial["energy"] + m + (m - 1) * xx) < 1e-10, "Wrong initial energy")
    require(abs(initial["fidelity"] * n / (1 + xx) ** (m - 1) - 1) < 1e-9, "Wrong seed")
    if "requested_trials" in header:
        require(len(data) == header["requested_trials"], "Missing trial")
    usage = ""
    if profile is not None:
        peak = validate_profile(header, profile)
        usage = f" peak {peak / MIB:.2f} MiB"
    for i, d in enumerate(data):
        require(d["passed"] and d["trial"] == i and number(d["seconds"]), "Incomplete trial")
        require(d["largest_bond"] == n, "Incorrect rank")
        require(len(d["sweep_energies"]) == sweeps, "Missing sweep")
        require(all(map(math.isfinite, d["sweep_energies"])), "Invalid sweep energy")
        require(abs(d["sweep_energies"][-1] - d["energy"]) < 1e-9, "Energy mismatch")
        validate_state(d, n, -2 * m)
    require(final["first_seconds"] == data[0]["seconds"], "Wrong first call time")
    t = median(d["seconds"] for d in data[1:]) if len(data) > 1 else None
    require(t == final["median_after_first"], "Wrong median")
    worst = max(d["residual"] for d in data)
    if functional:
        timing = "functional only"
    else:
        require(len(data) >= 4, "Need warmup and at least three repetitions")
        timing = f"{t:.5g} s"
    print(f"rank {n} {timing}{usage} max residual {worst:.3g}")


def validate_profile(header, profile):
    n, m = header["required_rank"], header["pairs"]
    controls = header["controls"]
    sweeps = controls["sweeps"]
    peak = profile["pool_peak_bytes"]
    require(
        header["device"]["device_bytes"] >= peak > profile["pool_initial_bytes"] >= 0,
        "Invalid peak",
    )
    require(abs(profile["profile_energy"] + 2 * m) < 1e-9, "Profile mismatch")
    width = 2 * m - 1
    expected = 2 * width * sweeps
    require(profile["counts"]["svd"] == expected, "Missing two-site splits")
    # Tiny problems may use the direct dense diagonalization at every site.
    require(number(profile["event_ms"]["svd"]), "Missing SVD time")
    if m > 2:
        require(
            profile["counts"]["action"] > 0 and number(profile["event_ms"]["action"]),
            "Missing actions",
        )
    # The 0.6 sweeps ended at rank 1024. All newer sweeps record the
    # arithmetic and dimensions of every split in the instrumented solve.
    if "requested_trials" in header or n > 1024:
        validate_state(profile["profile_checked"], n, -2 * m)
        splits = profile["split_shapes"]
        require(len(splits) == expected, "Missing split shapes")
        real = header["real_seed"] and controls.get("real_if_possible", False)
        dtype = "float64" if real else "complex128"
        require(
            all(a > 0 and b > 0 and dt == dtype for a, b, dt in splits), "Unexpected arithmetic"
        )
        for i in range(0, expected, width):
            forward = (i // width) % 2 == 0
            require(splits[i][0 if forward else 1] == 2, "Incorrect first boundary")
            require(splits[i + width - 1][1 if forward else 0] == 2, "Incorrect last boundary")
            require(splits[i + m - 1][:2] == [n, n], "Incorrect center split")
    return peak


def validate_grad(rows):
    header, *data = rows
    methods = {d["method"] for d in data}
    require({"magicq", "magicq_checkpoint", "quimb_exact"} <= methods, "Missing peer")
    count = sum(1 for d in data if d["method"] == "magicq")
    for key in sorted(methods):
        *trials, summary = [d for d in data if d["method"] == key]
        require(len(trials) + 1 == count and len(trials) >= 3, "Need three measured gradients")
        for i, d in enumerate(trials):
            require(d["passed"] and d["trial"] == i and number(d["seconds"]), "Missing run")
            require(d["peak_allocated"] > d["extra_allocated"] > 0, "Invalid peak")
            require(0 <= d["value_error"] < 1e-10 and 0 <= d["ad_error"] < 1e-8, "Wrong W2")
            require(0 <= d["max_gradient_delta"] < 1e-9, "Site gradient mismatch")
        t = median(d["seconds"] for d in trials)
        require(t == summary["median_seconds"], "Wrong median")
        peak = max(d["peak_allocated"] for d in trials)
        print(f"{header['sites']}x{header['chi']} {key} {t:.5g} s {peak / MIB:.2f} MiB")


def validate_budget(rows):
    (record,) = rows
    current = record["magicq"]
    require(current["status"] == "passed", "Budget exceeded")
    require(0 < current["peak_bytes"] <= record["mib"] * MIB, "Invalid budget")
    times = current["seconds"]
    require(len(times) == record["repeat"] >= 3 and all(map(number, times)), "Missing trials")
    require(median(times) == current["median_seconds"], "Invalid median")
    errors = current["projection_errors"]
    require(len(errors) == 1 + len(times) and all(0 <= e < 1e-10 for e in errors), "Projection")
    require(record["previous"]["status"] in {"passed", "budget_exceeded"}, "Missing baseline")
    print(f"{record['bond']} {median(times):.4g} s peak {current['peak_bytes'] / MIB:.2f} MiB")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument(
        "--functional",
        action="store_true",
        help="Check a DMRG solve without claiming repeated timings",
    )
    args = p.parse_args()
    for f in args.files:
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        print(f.name)
        if "mib" in rows[0]:
            validate_budget(rows)
        elif "required_rank" in rows[0]:
            validate_dmrg(rows, functional=args.functional)
        elif "center_words" in rows[0]:
            validate_pair(rows)
        elif "plateau_sites" in rows[0]:
            validate_grad(rows)
        else:
            validate_kernel(rows)


if __name__ == "__main__":
    main()
