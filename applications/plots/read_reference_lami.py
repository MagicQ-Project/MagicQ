"""Digitize the vector artists in Lami & Collura, arXiv:2303.05536v2, Fig. 4.

Usage: python3 applications/plots/read_reference_lami.py /path/to/2303.05536v2.pdf
Save only numeric coordinates. The self-reported MPS error bars and the exact
curve are separate artists. The latter is interpolated at the published markers.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import numpy as np
import pymupdf

def read_figure(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != "5f7f6e40a309ec5c901044396655dc3fccd255382fdac93af52d0a89aa08cc89":
        raise ValueError("Use the archived arXiv version specified in reference-files.csv")
    # Labelled abscissae 0 and 1; labelled ordinates 0 and 0.1.
    x0, dx = 359.95166015625, 413.3887023925781 - 359.95166015625
    y0, dy = 153.15919494628906, (153.15919494628906 - 129.8248291015625) * 10
    markers, lines = {}, {}
    with pymupdf.open(pdf) as doc:
        for artist in doc[3].get_drawings():
            color, r, items = artist["color"], artist["rect"], artist["items"]
            if artist["type"] != "s" or not color or r.x0 < x0 - .01 or r.y0 > 160:
                continue
            rgb = tuple(round(v, 3) for v in color)
            index = {(0.122, 0.467, 0.706): 1, (1., .498, .055): 2}.get(rgb)
            if index is None:
                continue
            if len(items) > 100:
                if not all(s[0] == "l" for s in items):
                    raise ValueError("Expected a vector polyline for the exact curve")
                pts = [items[0][1]] + [seg[2] for seg in items]
                lines[index] = [( (pt.x-x0)/dx, (y0-pt.y)/dy) for pt in pts]
            elif len(items) == 1 and r.width < .0001:
                h = (r.x0-x0)/dx
                if abs(h-round(h,1)) < 1e-5 and -.01 <= h <= 3.51:
                    markers[round(h,1),index] = ((y0-(r.y0+r.y1)/2)/dy, r.height/(2*dy))
    if len(markers)!=72 or set(lines)!={1,2}:
        raise ValueError("Unexpected source artist count")
    for (h,index),(center,err) in sorted(markers.items()):
        x,y = zip(*lines[index])
        yield h,index,center,err,float(np.interp(h,x,y))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"data/reference-tn-ising03.csv")
    args=parser.parse_args()
    rows=list(read_figure(args.pdf))
    with args.output.open("w",newline="") as file:
        w=csv.writer(file,lineterminator="\n")
        w.writerow(["h","order","published_mps_nats","published_mps_errorbar","published_exact_curve_nats"])
        w.writerows(rows)

if __name__ == "__main__":
    main()
