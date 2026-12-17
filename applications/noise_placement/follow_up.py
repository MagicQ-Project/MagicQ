"""Ten-site replication of the largest exploratory eight-site disagreement.

Use fresh circuits to test a single condition. This intentionally does not
represent the full grid and must be reported separately from the main study.
"""

import argparse
import hashlib
import json
from pathlib import Path

import simulate


def configure():
    # The spawn worker also executes this module before importing the jobs.
    simulate.N = 10
    simulate.CHANNELS = ("dephase",)
    simulate.RATES = (0.09,)
    simulate.DEPTHS = (4,)
    simulate.COHORT = {"train": (64000, 16), "test": (66000, 32)}


if __name__ in ("__main__", "__mp_main__"):
    configure()

if __name__ == "__main__":
    import summarize

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        simulate.run(args.output, "test", args.workers)
        metadata = args.output / "environment.json"
        record = json.loads(metadata.read_text())
        record["follow_up_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        metadata.write_text(json.dumps(record, indent=2) + "\n")
    summarize.main(args.output)
