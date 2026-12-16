"""Identify CPU hotspots in the 128-site XX solve. Profiler time is diagnostic only."""

import cProfile
import json
from pathlib import Path
import pstats

import magicq as mq
from magicq import gpu_sweeps


def main():
    n = 128
    h = mq.OperatorMPO.xxz(n, 0.0)
    state = mq.MPS.product("01" * (n // 2))
    with cProfile.Profile() as profile:
        result = gpu_sweeps.dmrg(
            h,
            state,
            sweeps=6,
            initial_jitter=0,
            early_stop=False,
            max_bond=64,
            cutoff=1e-12,
            tolerance=1e-10,
            krylov_dimension=32,
            backend="numpy",
        )
    stats = pstats.Stats(profile)
    rows = []
    for (src, line, name), (_, count, own, inclusive, _) in stats.stats.items():
        if src.endswith(("gpu_sweeps.py", "_linalg.py")):
            rows.append(
                dict(
                    module=Path(src).name,
                    line=line,
                    name=name,
                    calls=count,
                    self_seconds=own,
                    inclusive_seconds=inclusive,
                )
            )
    print(
        json.dumps(
            dict(
                version=mq.__version__,
                n=n,
                energy=result.sweep_energies[-1],
                total_seconds=stats.total_tt,
                rows=sorted(rows, key=lambda r: -r["self_seconds"])[:15],
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
