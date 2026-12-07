"""Repeat CPC timing suites in fresh processes. Run on one idle CPU allocation.

Usage: python3 benchmarks/referee_suites.py {external,long-xor,hadamag} BUILD DEST
For hadamag, also pass --project with an instantiated HadaMAG checkout.
The published external, MPS and specialist scans already contain the first
seven-repeat sweep. This runner produces the other two and three sweeps of
the new long-XOR and active-truncation cells. Order seeds vary across sweeps.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["external", "long-xor", "hadamag"])
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", required=True)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--revision")
    args = parser.parse_args()
    if args.suite == "hadamag" and args.project is None:
        parser.error("HadaMAG requires --project")
    root = args.output.resolve()
    build = args.build.resolve()
    if not build.is_dir():
        parser.error("provide the directory containing the compiled C++ benchmarks")
    first_sweep = 2 if args.suite == "hadamag" else 1
    for sweep in range(first_sweep, 4):
        seed = str(63241 + 1049 * sweep)
        calls = []
        if args.suite == "long-xor":
            calls.append(("long-xor", ["run_scalar.py", build / "magicq_scalar_bench", "long-xor"], 3))
        elif args.suite == "external":
            if sweep > 1:
                calls.append(
                    ("external", ["run_scalar.py", build / "magicq_scalar_bench", "external"], 7)
                )
                calls.append(("mps", ["run_mps.py", build / "magicq_mps_bench"], 7))
            calls.append(("deep", ["run_mps.py", build / "magicq_mps_bench", "--deep"], 7))
        else:
            calls.append(
                ("hadamag", ["compare_hadamag.py", build / "magicq_scalar_bench", args.project], 7)
            )
        for name, spec, repeats in calls:
            folder = root / f"{name}-{sweep}"
            driver, executable, *extra = spec
            command = [sys.executable, HERE / driver, executable]
            if name == "hadamag":
                command.extend([*extra, folder, "--julia", args.julia])
                if args.revision:
                    command.extend(["--upstream-revision", args.revision])
            else:
                command.extend([folder, *extra, "--label", args.label])
            command.extend(["--rounds", str(repeats), "--order-seed", seed])
            # A single-thread exact-state reference is computed outside the deep timing window.
            env = {
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
            subprocess.run(command, check=True, env=env)
            print(f"{name} sweep {sweep} complete", flush=True)


if __name__ == "__main__":
    main()
