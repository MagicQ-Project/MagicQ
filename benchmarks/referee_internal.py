"""Repeat current CPU kernels, qutrit representations and the original/final prefix contraction.

The first seven-repeat sweep resides in applications/data/cpu03-*. The independent
second and third sweeps here write their raw output in separate directories.
Build the optional prior prefix executable against the ordered-loop revision
81cbf32 using the same benchmark driver and compiler as the release.
"""

import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--prior-prefix", type=Path)
    args = parser.parse_args()
    build = args.build.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    stages = [("fused_gemm", build / "magicq_mixed_prefix_bench")]
    if args.prior_prefix:
        stages.append(("ordered_loops", args.prior_prefix.resolve()))
    for sweep in (2, 3):
        seed = 63241 + 1049 * sweep
        subprocess.run(
            [
                sys.executable, HERE / "run_scalar.py", build / "magicq_scalar_bench",
                args.output / f"ablation-{sweep}", "ablation", "--label", args.machine,
                "--order-seed", str(seed), "--rounds", "7",
            ],
            check=True,
        )
        with (args.output / f"qutrit-{sweep}.csv").open("w") as out:
            subprocess.run([build / "magicq_qutrit_bench", "6", "7"], stdout=out, check=True)
        order = stages if sweep == 2 else list(reversed(stages))
        for stage, exe in order:
            subprocess.run(
                [
                    sys.executable, HERE / "run_prefix.py", exe,
                    args.output / f"prefix-{stage}-{sweep}.csv",
                    "--machine", args.machine, "--stage", stage, "--order-seed", str(seed),
                ],
                check=True,
            )
        print(f"Internal CPU sweep {sweep} complete", flush=True)


if __name__ == "__main__":
    main()
