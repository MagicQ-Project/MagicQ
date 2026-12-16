"""Validate the archived NVIDIA L4 measurements, then print median wall times."""

import json
import math
from pathlib import Path
from statistics import median
import re

ROOT = Path(__file__).resolve().parent / "data" / "l4"
SIZES = [10, 12, 14, 16, 18]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(name, sizes):
    records = [json.loads(line) for line in (ROOT / name).read_text().splitlines()]
    require([row["n"] for row in records] == sizes, f"Missing or repeated sizes in {name}")
    return {row["n"]: row for row in records}


def durations(samples, expected):
    require(len(samples) == expected, f"Expected {expected} repetitions")
    require(all(math.isfinite(x) and x > 0 for x in samples), "Invalid time")
    return median(samples)


def main():
    hashes = {}
    for line in (ROOT / "vectors.txt").read_text().splitlines():
        digest, path = line.split()
        hashes[path] = digest
    peers = {}
    for line in (ROOT / "peer.txt").read_text().splitlines():
        if line.startswith("HADA "):
            _, n, val, batch, threads, cold, _ = line.split(maxsplit=6)
            n = int(n)
            timings = json.loads(re.findall(r"\[[^\]]*\]", line)[-1])
            require(n not in peers, f"Duplicate reference at {n}")
            peers[n] = (float(val), timings)
    scalar = table("sre6.jsonl", SIZES)
    scalar.update(table("sre7.jsonl", [10, 12]))
    reverse = table("sre7_reverse.jsonl", [12, 10])
    full = table("full6.jsonl", SIZES)
    early = table("sre3.jsonl", SIZES)
    print("n   M2            scalar/ms   HadaMAG/ms   ratio   full/ms   early/ms   max difference")
    for n in SIZES:
        require(hashes[f"vector{n}.bin"] == hashes[f"mq6/vector{n}.bin"], "Input mismatch")
        ref, samples = peers[n]
        count = 3 if n == 18 else 10
        peer = durations(samples, count)
        t = durations(scalar[n]["ms"], count)
        h = durations(full[n]["ms"], count)
        old = durations(early[n]["ms"], 10)
        values = [scalar[n]["sre"], full[n]["sre"], early[n]["sre"]]
        if n in reverse:
            durations(reverse[n]["ms"], 10)
            values.append(reverse[n]["sre"])
        err = max(abs(x - ref) for x in values)
        require(all(math.isfinite(x) for x in values) and err < 1e-10, f"SRE mismatch at {n}")
        print(
            n, f"{ref:.10f} {t:10.4f} {peer:12.4f} {peer / t:7.3f} {h:10.4f} {old:10.4f} {err:.3g}"
        )

    print("n   fourth/ms   torch/ms  ratio   error")
    for n, row in table("mixed6.jsonl", [8, 10, 12, 13, 14]).items():
        a, b = (durations(row["ms"][name], 10) for name in ("cuda", "torch"))
        v = row["values"]
        require(math.isclose(v["cuda"], v["torch"], rel_tol=1e-10, abs_tol=1e-14), "Mixed mismatch")
        print(n, f"{a:11.4f} {b:10.4f} {b / a:6.2f} {abs(v['cuda'] - v['torch']):.3g}")

    for source in ("torch6.json", "torch6n12.json"):
        row = json.loads((ROOT / source).read_text())
        a, b = (durations(row["ms"][name], 10) for name in ("magicq", "torch"))
        require(row["max_abs"] < 1e-10, "Noisy evolution mismatch")
        print(row["n"], a, b, row["median_torch_over_magicq"], row["bootstrap_95"], row["max_abs"])
    evolution = json.loads((ROOT / "evo6.json").read_text())
    require(evolution["noise_max_abs"] < 1e-10, "CuPy mismatch")
    chain = evolution["tebd"]
    require(chain["sites"] == 128 and chain["max_abs"] < 1e-9, "Chain mismatch")
    print(chain, evolution["cupy_over_cuda"])
    rows = (ROOT / "valid7.log").read_text().splitlines()
    require([int(s.split()[0]) for s in rows] == [12, 13, 15, 17, 18], "Missing analytic check")
    for line in rows:
        n, fast, hist, expected, purity = map(float, line.split())
        exact = (n // 2) * math.log2(4 / 3)
        require(all(abs(x - exact) < 1e-10 for x in (fast, hist, expected)), "Product mismatch")
        require(abs(purity - 1) < 1e-10, "Invalid purity")


if __name__ == "__main__":
    main()
