"""Measure local MPS reverse-mode memory at large physical bond dimensions."""

import argparse
import contextlib
import io
import json
import time

import torch

from torch_grad import chain_case, hardware


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cuda", "rocm"), default="cuda")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=1203)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("Choose at least one repeat.")
    args.double = True
    hardware(args.device)
    for sites, bond in [(128, 128), (256, 256), (96, 512)]:
        args.chain_sites = sites
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            chain_case(args, bond)
        torch.cuda.synchronize()
        data = json.loads(buf.getvalue())
        data.update(
            peak_torch_bytes=torch.cuda.max_memory_allocated(),
            total_seconds=time.perf_counter() - start,
            actual_max_bond=min(2 ** (sites // 2), bond),
        )
        print(json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
