"""Read Fig. 4(a,b) of Haug & Piroli, arXiv:2207.13076v3 (2023).

The PDF encodes each colored curve as the filled outline of a stroke. Intersect
that outline with a vertical line at each chosen h. The midpoint locates the
curve in log space and the two bounds describe its drawn width, not statistical
uncertainty. No reference value is used in preparing or optimizing an MPS.
Panel (b) contains unlabelled markers on logarithmic axes. The output records
their centres and bond caps; the source does not attach a field to a marker.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
import pymupdf

SHA = "408963054fd47dc28ceb3bc0a2a1b7b2b01ea7caf5c070d8df8bb87e89467b6d"
COLORS = {(0.220,0.424,0.690):2, (0.984,0.502,0.447):3, (0.200,0.628,0.173):4,
          (0.992,0.749,0.435):6, (0.890,0.102,0.110):8}

def bond_cap(fill):
    # PDF fill values use quantized channels; preserve the calibration of panel (a).
    return COLORS.get(tuple(round(round(float(v),4)+1e-7,3) for v in fill))

def check_pdf(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != SHA:
        raise ValueError("Use arXiv:2207.13076v3 as specified in reference-files.csv")

def intersections(artist, x):
    hits = []
    for item in artist["items"]:
        p = np.array([list(pt) for pt in item[1:]])
        if item[0] == "c":
            t = np.linspace(0,1,33)[:,None]
            p = (1-t)**3*p[0] + 3*(1-t)**2*t*p[1] + 3*(1-t)*t**2*p[2] + t**3*p[3]
        elif item[0] != "l":
            raise ValueError(f"Unexpected PDF path kind {item[0]}")
        for (x0,y0),(x1,y1) in zip(p,p[1:]):
            if min(x0,x1) <= x < max(x0,x1):
                hits.append(y0 + (y1-y0)*(x-x0)/(x1-x0))
    return hits

def read(pdf):
    check_pdf(pdf)
    # Tick centers h=(0.4,1.2), |m-m_ED|=(1e-2,1e-7), from the vector axes.
    x_lo, x_hi = 176.46282958984375, 282.5909729003906
    y_top, y_bottom = 62.24959, 144.01044
    def error(y): return 10**(-2 - 5*(y-y_top)/(y_bottom-y_top))
    with pymupdf.open(pdf) as doc:
        curves = [a for a in doc[6].get_drawings() if a["type"] == "f"
                  and 174 < a["rect"].x0 < 178 and a["rect"].width > 100
                  and 65 < a["rect"].y0 < 150 and a["rect"].y1 < 160]
    if len(curves) != 5: raise ValueError("Expected five colored Fig. 4(a) curves")
    for a in curves:
        cap = bond_cap(a["fill"])
        if cap is None:
            raise ValueError("Unknown panel (a) curve colour")
        for j in range(17):
            x = x_lo + (x_hi-x_lo)*j/16
            crossings = intersections(a,x)
            if len(crossings) < 2: raise ValueError(f"Missing curve at h={0.4+j*.05} cap={cap}")
            low,high = min(crossings),max(crossings)
            yield [round(.4+j*.05,2),cap,error((low+high)/2),error(high),error(low)]

def read_scatter(pdf):
    check_pdf(pdf)
    # The major-tick centres are in PDF points, y increasing downward.
    x_lo, x_hi = 384.8723, 465.6035   # 10^-11 and 10^-3
    y_top, y_bottom = 61.569, 159.328  # 10^-2 and 10^-8
    # Each marker has a filled shape and a separate wider outline. Only the
    # fill is used. This also excludes legend entries and the diagonal guide.
    segments = {2:8, 3:12, 4:3, 6:3, 8:4}
    counts = dict.fromkeys(segments, 0)
    rows = []
    with pymupdf.open(pdf) as document:
        for path in document[6].get_drawings():
            if path["type"] != "f" or path.get("fill") is None:
                continue
            cap = bond_cap(path["fill"])
            if cap is None or len(path["items"]) != segments[cap]:
                continue
            box = path["rect"]
            x = (box.x0 + box.x1) / 2
            y = (box.y0 + box.y1) / 2
            if not (365.04 < x < 481.81 and y_top < y < y_bottom):
                continue
            if not (1.24 < box.width < 1.33 and 1.24 < box.height < 1.33):
                raise ValueError("Unexpected geometry of a panel (b) marker")
            infidelity = 10**(-11 + 8*(x-x_lo)/(x_hi-x_lo))
            error = 10**(-2 - 6*(y-y_top)/(y_bottom-y_top))
            rows.append((cap, infidelity, error))
            counts[cap] += 1
    if counts != {2:101, 3:101, 4:101, 6:101, 8:100}:
        raise ValueError(f"Unexpected visible marker counts in panel (b): {counts}")
    return sorted(rows)

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf",type=Path)
    ap.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"data/reference-replica-ising03.csv")
    ap.add_argument("--scatter-output",type=Path,help="also save every visible marker in Fig. 4(b)")
    args=ap.parse_args()
    rows=sorted(read(args.pdf))
    with args.output.open("w",newline="") as stream:
        table=csv.writer(stream,lineterminator="\n")
        table.writerow(["h","cap","published_abs_error_nats","stroke_low","stroke_high"])
        table.writerows(rows)
    if args.scatter_output:
        points = read_scatter(args.pdf)
        with args.scatter_output.open("w",newline="") as stream:
            table=csv.writer(stream,lineterminator="\n")
            table.writerow(["cap","published_infidelity","published_abs_error_nats"])
            table.writerows(points)
