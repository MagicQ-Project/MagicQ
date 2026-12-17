"""Run all gallery notebooks offline with the installed MagicQ wheel."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TARGET = ROOT / "docs" / "_static" / "gallery"
HAAR = ROOT / "applications" / "haar.ipynb"
CASES = ("placement", "noise", "mpemba", "criticality", "spreading", "gradients")


def run(path, write=False):
    import magicq

    header = (ROOT / "include" / "magicq" / "version.hpp").read_text(encoding="utf-8")
    parts = dict(re.findall(r"^#define MAGICQ_VERSION_(MAJOR|MINOR|PATCH) (\d+)$", header, re.M))
    expected = ".".join(parts[key] for key in ("MAJOR", "MINOR", "PATCH"))
    if magicq.__version__ != expected:
        raise RuntimeError(f"Expected MagicQ {expected}, found {magicq.__version__}.")
    print(f"Checking {path.name}")
    namespace = {"__name__": "__main__"}
    book = json.loads(path.read_text(encoding="utf-8"))
    with plt.rc_context(), patch.object(plt, "show"):
        figures = 0
        for number, cell in enumerate(book["cells"]):
            if cell["cell_type"] != "code":
                continue
            tags = cell["metadata"].get("tags", [])
            if "install" in tags:
                continue
            source = "".join(cell["source"])
            exec(compile(source, f"{path.name} cell {number}", "exec"), namespace)
            if "figure" in tags:
                figures += 1
                figure = namespace["fig"]
                figure.canvas.draw()
                if write and path != HAAR:
                    TARGET.mkdir(parents=True, exist_ok=True)
                    if path.stem == "placement":
                        figure.savefig(TARGET / "placement.svg", metadata={"Date": None})
                    else:
                        figure.savefig(TARGET / f"{path.stem}.png", dpi=180)
        plt.close("all")
        if figures != 1:
            raise ValueError(f"Expected one result cell in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the gallery previews")
    args = parser.parse_args()
    # Keep notebook downloads and generated PDFs out of the checkout. The Haar
    # cell verifies its local archive against the same SHA-256 it uses in Colab.
    block_network = patch("socket.socket.connect", side_effect=RuntimeError("Offline gallery"))
    with TemporaryDirectory() as temp, block_network:
        shutil.copyfile(HAAR.with_name("haar_spreading.csv"), Path(temp) / "haar_spreading.csv")
        cwd = Path.cwd()
        try:
            os.chdir(temp)
            for name in CASES:
                run(HERE / f"{name}.ipynb", args.write)
            run(HAAR)
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    main()
