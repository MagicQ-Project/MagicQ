"""Compare a freshly computed CSV with archived rows, using the standard library.

    python3 docs/snippets/compare_csv.py NEW.csv ARCHIVE.csv [COLUMN=VALUE ...]
    python3 docs/snippets/compare_csv.py NEW.csv ARCHIVE.csv --strict --key n,seed --atol 1e-12

Filters select archived rows. By default, compare corresponding rows on shared
columns, report the largest numerical difference, and require equal text. Two
NaNs match in report mode. Different numeric values alone do not fail the run.

Strict mode requires matching column names, unique nonempty headers, populated
cells and finite numbers. Set --key to match rows by unique identifiers instead
of file order. Keys always compare exactly. Other numeric fields must satisfy
abs(new - archived) <= atol + rtol * abs(archived). Both tolerances default to
zero. Comparison failures exit with status 1 and invalid arguments with 2.
"""

import argparse
import csv
import math
import sys
from decimal import Decimal, InvalidOperation


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def same(a, b):
    x, y = number(a), number(b)
    return a == b if x is None or y is None else x == y


def strict_value(text):
    """Preserve text and integer keys that cannot be represented by a float."""
    if not text.strip():
        raise ValueError("empty cell")
    try:
        value = Decimal(text)
    except InvalidOperation:
        return text
    if not value.is_finite() or not math.isfinite(float(value)):
        raise ValueError(f"nonfinite value {text!r}")
    return value


def tolerance(text):
    try:
        value = strict_value(text)
    except ValueError:
        value = None
    if not isinstance(value, Decimal) or value < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative tolerance")
    return value


def read_rows(path, strict):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=strict)
        headers = reader.fieldnames or []
        if strict and (not all(h.strip() for h in headers) or len(set(headers)) != len(headers)):
            raise ValueError(f"{path} has a blank or duplicate column name")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path} line {reader.line_num} has the wrong number of cells")
            rows.append(row)
        return headers, rows


def indexed(rows, keys, path):
    table = {}
    for i, row in enumerate(rows, start=1):
        try:
            values = {c: strict_value(v) for c, v in row.items()}
        except ValueError as exc:
            raise ValueError(f"{path} data row {i}, {exc}") from exc
        key = tuple(values[c] for c in keys) if keys else i
        if key in table:
            raise ValueError(f"duplicate key {key!r} in {path}")
        table[key] = values
    return table


def compare(args):
    new_header, new = read_rows(args.new, args.strict)
    old_header, old = read_rows(args.archive, args.strict)
    for condition in args.filters:
        column, sep, value = condition.partition("=")
        if not sep or column not in old_header:
            raise ValueError(f"invalid archive filter {condition!r}")
        if args.strict:
            selected = strict_value(value)
            old = [row for row in old if strict_value(row[column]) == selected]
        else:
            old = [row for row in old if same(row[column], value)]
    columns = [c for c in old_header if c in new_header]
    if not new or len(new) != len(old) or not columns:
        raise ValueError(
            f"cannot compare {len(new)} new rows, {len(old)} archived rows, "
            f"{len(columns)} shared columns"
        )
    if args.strict:
        if set(new_header) != set(old_header):
            raise ValueError(f"unmatched columns {sorted(set(new_header) ^ set(old_header))}")
        for key in args.key:
            if key not in columns:
                raise ValueError(f"unknown key column {key!r}")
        actual = indexed(new, args.key, args.new)
        expected = indexed(old, args.key, args.archive)
        if actual.keys() != expected.keys():
            missing = next(k for k in expected if k not in actual)
            raise ValueError(f"missing row for key {missing!r}")
        pairs = ((key, actual[key], expected[key]) for key in expected)
    else:
        pairs = ((i, a, b) for i, (a, b) in enumerate(zip(new, old), 1))

    worst, where, text_mismatch = 0.0, "", 0
    for key, a, b in pairs:
        for c in columns:
            if args.strict:
                x, y = a[c], b[c]
                if isinstance(x, str) or isinstance(y, str):
                    if x != y:
                        raise ValueError(f"text mismatch at {key!r}, column {c!r}")
                    continue
                d = abs(x - y)
                if d > args.atol + args.rtol * abs(y):
                    raise ValueError(
                        f"outside tolerance at {key!r}, column {c!r}, "
                        f"new {x}, archived {y}, absolute error {d}"
                    )
            else:
                x, y = number(a[c]), number(b[c])
                if x is None or y is None:
                    text_mismatch += a[c] != b[c]
                    continue
                if math.isnan(x) and math.isnan(y):
                    continue
                d = abs(x - y) if not (math.isnan(x) or math.isnan(y)) else math.inf
            if d > worst:
                worst, where = d, c
    print(
        f"{len(new)} rows, {len(columns)} shared columns, largest difference {worst:.3g}"
        + (f" (column {where})" if where else "")
    )
    if text_mismatch:
        raise ValueError(f"{text_mismatch} text values differ")
    return 0


def main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("new")
    parser.add_argument("archive")
    parser.add_argument("filters", nargs="*", metavar="COLUMN=VALUE")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--atol", type=tolerance)
    parser.add_argument("--rtol", type=tolerance)
    parser.add_argument("--key", action="append", default=[], metavar="COLUMN[,COLUMN...]")
    args = parser.parse_intermixed_args(argv[1:])
    if not args.strict and (args.atol is not None or args.rtol is not None or args.key):
        parser.error("--atol, --rtol and --key require --strict")
    args.atol = args.atol or Decimal(0)
    args.rtol = args.rtol or Decimal(0)
    args.key = [name.strip() for fields in args.key for name in fields.split(",")]
    if not all(args.key) or len(set(args.key)) != len(args.key):
        parser.error("key column names must be unique and nonempty")
    try:
        return compare(args)
    except (ValueError, OSError, csv.Error, ArithmeticError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
