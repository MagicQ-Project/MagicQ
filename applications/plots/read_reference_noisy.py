"""Extract visible data vertices in Haug & Tarabunga, arXiv:2504.18098v1, Fig. 2(a).

The plotting rectangle cuts the original lines at W=-1. Vertices in the PDF
path below that boundary are omitted. The source supplies no per-seed values.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import pymupdf

COLORS = [(56,108,176),(251,128,114),(51,160,44),(253,191,111),(227,26,28)]
SHA = "ba434de22a1462a7c96982856158ef8deed88b825ad106a2ff74a37bb1dedc82"


def read_points(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SHA:
        raise ValueError("Use the cited arXiv:2504.18098v1 PDF")
    seen = set()
    with pymupdf.open(pdf) as doc:
        for line in doc[4].get_drawings():
            rect, items = line["rect"], line["items"]
            if line["type"] != "s" or abs(rect.x0-83.03664) > .001 or len(items) < 80:
                continue
            color = tuple(round(v*255) for v in line["color"])
            if color not in COLORS: continue
            n = 2+2*COLORS.index(color)
            if n in seen or any(v[0] != "l" for v in items):
                raise ValueError("Unexpected duplicate or curved path")
            seen.add(n)
            for point in [items[0][1]]+[v[2] for v in items]:
                depth = (point.x-83.03664)/((168.04282-83.03664)/100)
                witness = (125.35929-point.y)/((125.35929-103.62197)/2)
                if witness < -1-1e-5: continue
                if abs(depth-round(depth)) > .001:
                    raise ValueError("Unexpected noninteger depth")
                yield n,round(depth),witness
    if seen != {2,4,6,8,10}: raise ValueError("Missing published curve")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf",type=Path)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"data/reference-mixed-noisy03.csv")
    args=p.parse_args()
    rows=sorted(read_points(args.pdf))
    with args.output.open("w",newline="") as stream:
        out=csv.writer(stream)
        out.writerow(["n","depth","published_filtered_w3_nats"])
        out.writerows(rows)
    print(f"{len(rows)} visible published vertices")
