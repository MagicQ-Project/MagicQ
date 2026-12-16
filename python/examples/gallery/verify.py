"""Run the checked-in gallery with an installed MagicQ 0.7.0, NumPy, Matplotlib and PyTorch."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
TARGET = HERE.parents[2] / "docs" / "_static" / "gallery"


def run(path, write=False):
    import magicq

    if magicq.__version__ != "0.7.0":
        raise RuntimeError("Use the MagicQ 0.7.0 wheel for this gallery.")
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
                if write:
                    TARGET.mkdir(parents=True, exist_ok=True)
                    figure.savefig(TARGET / f"{path.stem}.png", dpi=180)
                plt.close(figure)
        if figures != 1:
            raise ValueError(f"Expected one result figure in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the website figures")
    args = parser.parse_args()
    for name in ("noise", "mpemba", "criticality", "spreading", "gradients"):
        run(HERE / f"{name}.ipynb", args.write)


if __name__ == "__main__":
    main()
