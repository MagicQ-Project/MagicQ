"""Recheck the comparisons in the MagicQ software paper using the archived CSVs.

Each comparison retains the observable's original unit. Printed values, data
read from a PDF path, analytic formulas and independent solvers are labelled
separately. Raw measurements and source-file hashes live alongside the output.
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def table(stem):
    return pd.read_csv(DATA / (stem+".csv"), float_precision="round_trip")


def main():
    rows=[]
    def record(source, locator, comparison, unit, difference, left_rows=None, reference_rows=None):
        a=np.array(difference, dtype=float)
        if not len(a) or not np.isfinite(a).all():
            raise ValueError("Empty or non-finite comparison: "+comparison)
        rows.append(dict(source=source,locator=locator,comparison=comparison,unit=unit,
                         points=len(a),computed_available=left_rows,reference_available=reference_rows,
                         mean_signed=a.mean(),rms=np.sqrt(np.mean(a*a)),max_abs=np.max(np.abs(a))))
    def paired(source,loc,description,unit,left,right,keys,x,y):
        q=left.merge(right,on=keys,validate="one_to_one",suffixes=("", "_ref"))
        record(source,loc,description,unit,q[x]-q[y],len(left),len(right))

    s="arXiv:2204.10061"
    a=table("bell-copies03")
    record(s,"Eq. 5","Clifford-encoded T copies versus exact count","bits",a.encoded_additive_bits-a.t_copies)
    record(s,"Eqs. 3-5","MPS Monte Carlo versus exact raw Bell magic","dimensionless",a.mps_mc_raw-a.raw_bell)

    s="arXiv:2303.05536v2"
    a=table("tn-phase03")
    for n,g in a.groupby("n"):
        for order in (1,2):
            record(s,"Fig. 3(a)",f"N={n}, M{order} samples versus analytic product curve",
                   "nats/site",g[f"m{order}"]-g[f"exact_m{order}"])
    published=table("reference-tn-ising03")
    rings=table("tn-ising03").rename(columns={"parameter":"h"})
    for order in (1,2):
        target=published[published.order==order]
        paired(s,"Fig. 4",f"N=14, M{order} versus digitized exact curve","nats/site",
               rings[rings.n==14],target,["h"],f"m{order}","published_exact_curve_nats")
    for n,g in rings.groupby("n"):
        record(s,"Fig. 4",f"N={n}, DMRG versus even-parity ring energy","J",g.energy-g.exact_energy)
    controls = table("tn-ising-control03")
    observed = rings[rings.n == 14].merge(controls, on=["n", "h", "cap", "seed"], validate="one_to_one")
    if len(observed) != len(controls) or len(observed) != 36:
        raise ValueError("Incomplete finite-ring eigenvector control")
    record(s, "Fig. 4, independent even-sector control", "Matrix-free energy versus Jordan-Wigner value",
           "J", controls.reference_energy - controls.jw_energy)
    for order in (1, 2):
        ref = observed[f"reference_m{order}"]
        record(s, "Fig. 4, independent even-sector control",
               f"M{order} of DMRG vector versus deterministic reference", "nats/site",
               observed[f"dmrg_m{order}"] - ref)
        record(s, "Fig. 4, independent even-sector control",
               f"sampled M{order} versus deterministic reference", "nats/site", observed[f"m{order}"] - ref)
    for (n, bond), group in table("tn-phase-binomial03").groupby(["n","centre_bond"]):
        if group["count"].sum() != group.shots.iloc[0] or group.k.nunique() != n+1:
            raise ValueError("Incomplete Clifford score histogram")
        record(s, "Fig. 3(a), independent structured Clifford control",
               f"N={n}, central bond {bond}, sampled score versus binomial law", "probability",
               group["count"]/group.shots-group.probability)

    s="arXiv:2207.13076v3"
    rep=table("replica-ising03")
    target=table("reference-replica-ising03")
    for cap,g in rep.groupby("cap"):
        paired(s,"App. C, Fig. 4(a)",f"cap {cap}, absolute M2 error versus digitized stroke centre",
               "nats/site",g,target[target.cap==cap],["h"],"abs_error_nats","published_abs_error_nats")
        positive = g.merge(target[target.cap == cap], on=["h", "cap"], validate="one_to_one")
        positive = positive[(positive.abs_error_nats > 0) & (positive.published_abs_error_nats > 0)]
        record(s, "App. C, Fig. 4(a)", f"cap {cap}, log error relative to digitized stroke centre",
               "decades", np.log10(positive.abs_error_nats / positive.published_abs_error_nats))
    g=rep.dropna(subset=["m_replica_nats"])
    record(s,"App. C","Independent four-replica versus dense Pauli contraction",
           "nats/site",g.m_replica_nats-g.m_dense_nats)

    s="arXiv:2504.18098v1"
    mixed=table("mixed-prefix03")
    for extra in ("mixed-critical03","mixed-fields03"):
        if (DATA/(extra+".csv")).exists():
            mixed=pd.concat([mixed,table(extra)],ignore_index=True)
    points=table("reference-mixed-prefix03")
    for panel in ("a","b"):
        ref=points[points.panel==panel]
        for (cap,method),g in mixed.groupby(["cap","method"]):
            if panel=="b": g=g[g.h==1]
            source_count=len(g)
            g=g.merge(ref,on=["n","h","ell"],validate="one_to_one")
            if len(g): record(s,f"Fig. 4({panel})",f"cap {cap}, {method} versus published vertices",
                              "nats",g.w2_nats-g.published_w2_nats,source_count,len(ref))
    fixed=mixed.query("n==80 and h==1 and method=='replica'")
    ref=points.query("panel=='a' and n==80 and h==1")
    for cap,g in fixed.groupby("cap"):
        paired(s,"Fig. 4(a) critical line",f"N=80, h=1, cap {cap}, full left-block curve","nats",
               g,ref,["n","h","ell"],"w2_nats","published_w2_nats")
    if (DATA/"mixed-fields03.csv").exists() and (DATA/"mixed-critical03.csv").exists():
        # These are the preassigned, full-prefix scans. Each field uses the
        # same variational bond cap for all 80 subsystem lengths.
        wanted = {0.1:10, 0.5:8, 0.8:8, 1.:8, 1.2:8, 2.:10, 4.:10}
        full = mixed.query("n==80 and method=='replica'").copy()
        full = full.loc[full.cap==full.h.map(wanted)]
        if len(full)!=560 or full.duplicated(["h","ell"]).any():
            raise ValueError("Incomplete seven-field mixed-state comparison")
        ref = points[points.panel=="a"]
        for h,g in full.groupby("h"):
            paired(s,"Fig. 4(a)",f"N=80, h={h:g}, cap {wanted[h]}, full curve","nats",
                   g,ref[ref.h==h],["n","h","ell"],"w2_nats","published_w2_nats")
        paired(s,"Fig. 4(a) all seven fields","All 560 original vertices with assigned caps 8 or 10",
               "nats",full,ref,["n","h","ell"],"w2_nats","published_w2_nats")
    circuits=table("mixed-noisy-summary03")
    ref=table("reference-mixed-noisy03")
    for (bc,n),g in circuits.groupby(["boundary","n"]):
        if n in ref.n.unique():
            paired(s,"Fig. 2(a)",f"{bc}, N={n}, 10-circuit mean versus published vertices","nats",
                   g,ref[ref.n==n],["depth"],"filtered_w3_nats","published_filtered_w3_nats")
    for bc in ("open","ring"):
        g=table("mixed-noisy-"+bc+"03").dropna(subset=["dense_check_error_nats"])
        record(s,"App. I",bc+", maximal standard/filtered disagreement against explicit density gates",
               "nats",g.dense_check_error_nats)
    if (DATA/"mixed-sampling-summary03.csv").exists():
        pref=table("mixed-sampling-summary03").dropna(subset=["direct_w2_nats"])
        record(s,"Fig. 4, mixed-block control","Independent conditional Pauli draws versus dense block",
               "nats",pref.w2_nats-pref.direct_w2_nats)

    paired("arXiv:2405.19577v4","Fig. 5(a)","20-site independent Gaussian sampler versus published vertices",
           "nats/site",table("ising"),table("reference-liu"),["h"],"density_nats","reference_nats")
    paired("arXiv:2606.13606v1","Fig. 1(e)","Infinite four-replica transfer versus published vertices",
           "bits/site",table("onset"),table("reference-onset"),["sublayers"],"annealed_bits_per_site","reference_bits")
    finite=table("xiao-deep03").query("n==16 and t<=2")
    tensors=table("xiao-shallow03").query("n==16").rename(columns={"sublayer":"t","m2_bits":"mps_bits"})
    paired("arXiv:2606.13606v1","finite open-chain control","Exact XOR versus independent MPS replicas",
           "bits",finite,tensors,["n","seed","t"],"m2_bits","mps_bits")
    for geom,raw,k in (("open","boundary-summary","sublayers"),("ring","diffusion-summary","sublayers"),
                       ("ring","diffusion-summary","periods")):
        g=table(raw).rename(columns={k:"t"})
        ref=table("reference-xiao")
        g=g[g.t.isin(ref.t)].copy()
        g["t"]=g.t.astype(int)
        paired("arXiv:2606.13606v1","Fig. 2(a)",f"{geom}, {k}, inverse gap versus published markers",
               "1/bit",g,ref,["t"],"inverse","reference_inverse_gap")

    target=table("reference-li")
    small=table("mpemba-summary").query("cap==48")
    for (alpha,prep),g in small.groupby(["alpha","preparation"]):
        ref=target[(target.alpha==alpha)&(target.preparation==prep)]
        paired("arXiv:2512.06775v1","Fig. 2",f"N=48, cap 48, alpha={alpha}, {prep}, digitized markers",
               "nats",g,ref,["theta_pi","t"],"delta","reference_nats")
    if (DATA/"mpemba-summary03.csv").exists():
        for (alpha,cap,prep),g in table("mpemba-summary03").query("n==48").groupby(["alpha","cap","preparation"]):
            ref=target[(target.alpha==alpha)&(target.preparation==prep)]
            paired("arXiv:2512.06775v1","Fig. 2",f"N=48, cap {cap}, alpha={alpha}, {prep}, common window",
                   "nats",g,ref,["theta_pi","t"],"delta","reference_nats")
    if (DATA/"edge-cutoff03.csv").exists():
        common=table("edge-cutoff03").query("alpha==1.5 and cap in [96,128]").copy()
        for cap,g in common.groupby("cap"):
            if not (g.purity>g.coherence).all():raise ValueError("Nonpositive dephased purity")
        keys=["n","alpha","seed","preparation","theta_pi","t"]
        matched=common[common.cap==96].merge(common[common.cap==128],on=keys,validate="one_to_one",suffixes=("_96","_128"))
        for (prep,theta,t),g in matched.groupby(["preparation","theta_pi","t"]):
            if g.seed.nunique()!=8: raise ValueError(f"Unmatched high-bond seeds at {prep}/{theta}/{t}")
        differences=[]
        for _,g in matched.groupby(["preparation","theta_pi","t"]):
            delta=[]
            for cap in (96,128):
                p=g[f"purity_{cap}"].mean()
                delta.append(np.log(p / (p-g[f"coherence_{cap}"].mean())))
            differences.append(delta[1]-delta[0])
        record("arXiv:2512.06775v1","Fig. 2 protocol","N=48, alpha=1.5, cap 128 minus 96 on the same eight geometries",
               "nats",differences)
    out=pd.DataFrame(rows)
    out.to_csv(DATA/"comparison03.csv",index=False,float_format="%.17g")
    print(f"{len(out)} comparisons written; see the raw units and comparison types in comparison03.csv")


if __name__=="__main__":
    main()
