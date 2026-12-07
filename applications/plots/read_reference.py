"""Digitize vector paths, in the coordinate systems of the cited PDF versions.
Usage: python applications/plots/read_reference.py directory_containing_the_three_arxiv_PDFs
Only numerical points are distributed. No reference points enter a simulation.
"""
import argparse
import csv
from pathlib import Path
import pymupdf

def vertices(path):
    items = path["items"]
    if any(item[0] != "l" for item in items):
        raise ValueError("expected a polyline")
    return [items[0][1], *(item[2] for item in items)]

def extract_li(doc):
    rows = []
    for path in doc[2].get_drawings():
        if path["type"] != "s" or len(path["items"]) != 20:
            continue
        pts = vertices(path)
        panel = min(range(3), key=lambda j: abs(pts[0].x - (99.79094 + 168.69433*j)))
        red, green, blue = path["color"]
        theta = .4 if blue > .6 else (.3 if green > .7 else .2)
        short = pts[0].y < 150
        y0 = 131.08861 if short else 243.42119
        for t, point in enumerate(pts):
            rows.append([5 if short else 1.5, ("TFS","TNS","TDWS")[panel],theta,t,
                         (y0 - point.y)/63.09250])
    if len(rows)!=378:
        raise ValueError("Li figure version or vector format changed")
    return ["alpha","preparation","theta_pi","t","reference_nats"],rows

def extract_liu(doc):
    red = next(p for p in doc[6].get_drawings() if p["type"]=="s" and len(p["items"])==26
               and p["color"]==(1.,0.,0.) and p["rect"].x0<100)
    return ["h","reference_nats"],[[round((pt.x-92.102875)/40.199,2),
            (188.369934-pt.y)/406.42150] for pt in vertices(red)]

def extract_xiao(doc):
    rows=[]
    for p in doc[3].get_drawings():
        if p["type"]!="fs" or len(p["items"])!=8 or not p.get("color"):
            continue
        if tuple(round(c,2) for c in p["color"])!=(.18,.36,.55):
            continue
        r=p["rect"]
        t=((r.x0+r.x1)/2-86.117956)/8.953387
        if 1<=round(t)<=9 and abs(t-round(t))<.01:
            rows.append([round(t),(186.76769-(r.y0+r.y1)/2)/155.87512])
    if len(rows)!=9:
        raise ValueError("Xiao figure version or marker format changed")
    return ["t","reference_inverse_gap"],rows

def extract_onset(doc):
    rows=[]
    for p in doc[2].get_drawings():
        if p["type"]!="s" or len(p["items"])!=8 or not p.get("color"):
            continue
        if tuple(round(c,2) for c in p["color"])!=(.12,.31,.47):
            continue
        r=p["rect"]; x=(r.x0+r.x1)/2; y=(r.y0+r.y1)/2
        # Logarithmic horizontal axis. Restrict to the first three published points.
        k=10**((x-423.9536)/(2*(441.3683-423.9536)/0.60205999))
        if 1<=round(k)<=3 and abs(k-round(k))<.01 and 145<y<192:
            rows.append([round(k),.4+(184.5189-y)/165.305])
    if len(rows)!=3:
        raise ValueError("thermodynamic figure markers changed")
    return ["sublayers","reference_bits"],rows

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("pdfdir",type=Path)
    args=ap.parse_args(); dest=Path(__file__).resolve().parents[1]/"data"
    for key,identifier,reader in [("li","2512.06775",extract_li),("liu","2405.19577",extract_liu),
                                   ("xiao","2606.13606",extract_xiao),("onset","2606.13606",extract_onset)]:
        with pymupdf.open(args.pdfdir/(identifier+".pdf")) as doc:
            header,rows=reader(doc)
        with (dest/("reference-"+key+".csv")).open("w",newline="") as stream:
            writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows)
if __name__=="__main__":
    main()
