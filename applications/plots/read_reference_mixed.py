"""Digitize the vector paths of Haug & Tarabunga, arXiv:2504.18098v1, Fig. 4.

Only stored curve vertices are exported. The PDF simplifies the n=160 polyline
in panel (b), so no value is asserted at an omitted vertex. Units are nats.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import pymupdf

COLORS = [(56,108,176),(251,128,114),(51,160,44),(253,191,111),(227,26,28),(178,223,138),(166,206,227)]
FIELDS = [.1,.5,.8,1.,1.2,2.,4.]
SIZES = [10,20,40,80,120,160]
SHA = "ba434de22a1462a7c96982856158ef8deed88b825ad106a2ff74a37bb1dedc82"

def rows(pdf):
    if hashlib.sha256(pdf.read_bytes()).hexdigest()!=SHA: raise ValueError("Expected arXiv:2504.18098v1")
    found=set()
    with pymupdf.open(pdf) as source:
        for a in source[5].get_drawings():
            rect=a["rect"]
            if a["type"]!="s" or not a["color"] or rect.y0<405 or rect.y1>481 or len(a["items"])<9: continue
            color=tuple(round(255*c) for c in a["color"])
            if color not in COLORS: continue
            k=COLORS.index(color)
            # Labelled x ticks (0,20)/(0,50), labelled y ticks (0,10)/(0,20).
            if abs(rect.x0-80.484)<.005:
                panel,n,h="a",80,FIELDS[k]
                x0,dx,y0,dy=79.3705,(101.6508-79.3705)/20,475.16556,(475.16556-446.34024)/10
            elif abs(rect.x0-203.619)<.005 and k<len(SIZES):
                panel,n,h="b",SIZES[k],1.
                x0,dx,y0,dy=203.06595,(230.74121-203.06595)/50,478.86295,(478.86295-449.17480)/20
            else: continue
            if any(v[0]!="l" for v in a["items"]): raise ValueError("Expected a straight polyline")
            pts=[a["items"][0][1]]+[v[2] for v in a["items"]]
            found.add((panel,n,h))
            for pt in pts:
                ell=(pt.x-x0)/dx
                if abs(ell-round(ell))>1e-3: raise ValueError("Unexpected subsystem length")
                yield panel,n,h,round(ell),(y0-pt.y)/dy
    if len(found)!=13: raise ValueError("Expected seven fields and six chain lengths")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf",type=Path)
    ap.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"data/reference-mixed-prefix03.csv")
    args=ap.parse_args()
    records=sorted(rows(args.pdf))
    with args.output.open("w",newline="") as stream:
        w=csv.writer(stream,lineterminator="\n")
        w.writerow(["panel","n","h","ell","published_w2_nats"])
        w.writerows(records)
