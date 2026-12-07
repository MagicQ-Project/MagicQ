"""Compare a freshly computed CSV with archived rows, column by column.

    python3 docs/snippets/compare_csv.py NEW.csv applications/data/ARCHIVED.csv [COLUMN=VALUE ...]

COLUMN=VALUE arguments keep only the archived rows with that value (compared as numbers
when both sides are numbers). The remaining rows must match NEW.csv row by row. The script
prints the largest absolute difference over the shared numeric columns. Text columns must
agree exactly, and two NaN values count as equal. Exit status 1 means the files do not
line up (different row counts, no shared columns or differing text). Standard library only.
"""

import csv
import math
import sys


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def same(a, b):
    x, y = number(a), number(b)
    return a == b if x is None or y is None else x == y


def main(argv):
    if len(argv) < 3:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    with open(argv[1], newline="") as f:
        new = list(csv.DictReader(f))
    with open(argv[2], newline="") as f:
        old = list(csv.DictReader(f))
    for condition in argv[3:]:
        column, _, value = condition.partition("=")
        old = [row for row in old if same(row.get(column, ""), value)]
    columns = [c for c in (old[0] if old else {}) if new and c in new[0]]
    if len(new) != len(old) or not columns:
        print(f"cannot compare: {len(new)} new rows, {len(old)} archived rows, "
              f"{len(columns)} shared columns", file=sys.stderr)
        return 1
    worst, where, text_mismatch = 0.0, "", 0
    for a, b in zip(new, old):
        for c in columns:
            x, y = number(a[c]), number(b[c])
            if x is None or y is None:
                text_mismatch += a[c] != b[c]
                continue
            if math.isnan(x) and math.isnan(y):
                continue
            d = abs(x - y) if not (math.isnan(x) or math.isnan(y)) else math.inf
            if d > worst:
                worst, where = d, c
    print(f"{len(new)} rows, {len(columns)} shared columns, largest difference {worst:.3g}"
          + (f" (column {where})" if where else ""))
    if text_mismatch:
        print(f"{text_mismatch} text values differ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
