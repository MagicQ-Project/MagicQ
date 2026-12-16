"""Build the plot data for the random-circuit gallery. Run beside the supplied haar_*.csv files."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def index(rows, n="n"):
    result = {(int(r[n]), int(r["t"])): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate size and layer")
    return result


def compile_grid(root):
    full = index(read(root / "haar_tn.csv"))
    check = index(read(root / "haar_check.csv"))
    ed = index(read(root / "haar_ed.csv"))
    small = index(read(root / "haar_exact.csv"), "N")
    sizes = (8, 10, 14, 16, 20, 32, 64, 128, 256, 512, 1024)
    assert set(full) == set(check) == {(n, t) for n in sizes for t in range(1, 21)}
    assert set(ed) == {(n, t) for n in (8, 10, 14, 16) for t in range(1, 21)}
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow("N t M2 delta Haar method chi192_delta chi300_delta ED SEM samples".split())
    fit = []
    for k, row in sorted(full.items()):
        n, t = k
        haar = (n - 2) * np.log(2) + np.log1p(3 * 2.0 ** (-n))
        raw = float(row["m2"])
        ref = float(check[k]["m2"])
        m = float(small[k]["M2"]) if n <= 10 else raw
        delta = haar - m
        assert 0 < m < haar and np.isfinite(ref)
        np.testing.assert_allclose(raw + float(row["delta"]), haar, atol=1e-12, rtol=0)
        if n <= 10:
            assert abs(raw - m) < 2e-4
        if t == 1:
            np.testing.assert_allclose(m, (n / 2) * np.log(7 / 4), atol=1e-10, rtol=0)
        if n >= 128 and 8 <= t <= 18:
            fit.append((t, np.log(delta / n)))
        fields = ["", "", ""]
        if k in ed:
            fields = [ed[k][x] for x in ("m2", "sem", "samples")]
            assert (
                0 < float(fields[0]) <= n * np.log(2)
                and float(fields[1]) > 0
                and int(fields[2]) >= 2
            )
            assert float(ed[k]["annealed"]) <= float(fields[0]) + 1e-12
        writer.writerow(
            [
                n,
                t,
                m,
                delta,
                haar,
                "exact" if n <= 10 else "chi300",
                haar - ref,
                haar - raw,
                *fields,
            ]
        )
    slope, intercept = np.polyfit(*zip(*fit), 1)
    print(f"220 points, 44 in fit. alpha = {-slope:.7f}, intercept = {intercept:.7f}")
    for r in read(root / "haar_timing.csv"):
        assert abs(float(r["direct_z"]) - float(r["magicq_z"])) < 1e-12
    return output.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sync-html", type=Path, help="Refresh only the embedded CSV of the gallery."
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    csv_data = compile_grid(root)
    (root / "haar_spreading.csv").write_bytes(csv_data.encode())
    if args.sync_html:
        html = args.sync_html.read_text(encoding="utf8")
        marker = '<script type="text/plain" id="grid">'
        prefix, payload = html.split(marker)
        _, suffix = payload.split("</script>", 1)
        args.sync_html.write_text(
            prefix + marker + "\n" + csv_data + "</script>" + suffix, encoding="utf8"
        )


if __name__ == "__main__":
    main()
