#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WHY does emission wavelength change?  Empirical driver analysis for the Br set.

For each physical descriptor (bond length, coordination, ligand EN, LF score,
distortion proxy), compute correlation with emission_nm. Also test the bond-
length -> wavelength relation WITHIN a fixed coordination number (to isolate
the ligand-field effect from the coordination effect).
This tells us which physical knob actually moves wavelength, so we can engineer
a better (physically-motivated) feature set instead of black-box screening.
"""
import os, pickle, csv, re
import numpy as np
from gnn_train import r2_score

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')
DESC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/cif_descriptors.csv')
HALIDE_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

DESC_COLS = ["n_mn_sites", "mn_cn_mean", "mn_cn_max", "mn_x_dist_mean",
             "mn_x_dist_min", "mn_x_dist_max", "mn_x_dist_std", "halo_dist_mean",
             "ligand_en_mean", "mn_x_cov", "lf_score", "n_halide_lig",
             "n_oxynit_lig", "n_carbon_lig", "mn_mn_min_dist",
             "has_br", "has_cl", "has_i", "has_f"]


def family_of(g):
    s = {m.group(1) for m in HALIDE_RE.finditer(g.get("formula") or "")
         if m.group(1) in ("Br", "Cl", "I", "F")}
    return next(iter(s)) if len(s) == 1 else ("mixed" if s else "none")


def load_desc():
    d = {}
    with open(DESC) as f:
        for r in csv.DictReader(f):
            d[r["cod_id"]] = r
    return d


def corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    if len(a) < 4:
        return float("nan"), len(a)
    pr = np.corrcoef(a, b)[0, 1]
    # spearman
    ra = a.argsort().argsort(); rb = b.argsort().argsort()
    sr = np.corrcoef(ra, rb)[0, 1]
    return pr, sr, len(a)


def main():
    with open(GRAPHS, "rb") as f:
        data = pickle.load(f)
    graphs = [g for g in data["graphs"] if g["n_atoms"] <= 500]
    desc = load_desc()
    br = [g for g in graphs if family_of(g) == "Br" and g.get("emission_nm") is not None]

    recs = []
    for g in br:
        d = desc.get(str(g["cod"]))
        if d is None:
            continue
        row = {"cod": g["cod"], "em": g["emission_nm"]}
        for c in DESC_COLS:
            try:
                row[c] = float(d[c])
            except (TypeError, ValueError):
                row[c] = float("nan")
        recs.append(row)
    print(f"Br emission-labeled with descriptors: n={len(recs)}")

    em = np.array([r["em"] for r in recs])
    print("\n=== Pearson / Spearman correlation of each descriptor with emission_nm ===")
    print(f"{'descriptor':18} {'Pearson':>9} {'Spearman':>9} {'n':>4}")
    results = []
    for c in DESC_COLS:
        pr, sr, n = corr([r[c] for r in recs], em)
        results.append((c, pr, sr, n))
    for c, pr, sr, n in sorted(results, key=lambda x: -abs(x[1] if x[1]==x[1] else 0)):
        print(f"{c:18} {pr:>9.3f} {sr:>9.3f} {n:>4}")

    # bond-length -> wavelength WITHIN coordination number
    print("\n=== Mn-X bond length vs emission, within fixed coordination ===")
    cn = np.array([r["mn_cn_mean"] for r in recs])
    dl = np.array([r["mn_x_dist_mean"] for r in recs])
    for cval in sorted(set(cn[~np.isnan(cn)])):
        mask = np.isclose(cn, cval) & ~np.isnan(dl) & ~np.isnan(em)
        if mask.sum() >= 4:
            pr, sr, n = corr(dl[mask], em[mask])
            print(f"  coord={cval:>4.0f} n={n:>3}  Mn-X dist vs emission  Pearson={pr:+.3f}  "
                  f"(expect NEGATIVE: shorter bond -> blue)")

    # show the raw direction: shortest vs longest Mn-Br bond subgroups
    print("\n=== quartile check: shortest vs longest Mn-Br bond ===")
    order = np.argsort(dl)
    lo = em[order[: len(order)//3]]
    hi = em[order[-len(order)//3:]]
    if len(lo) and len(hi):
        print(f"  shortest-bond third : emission mean={lo.mean():.1f} nm (n={len(lo)})")
        print(f"  longest-bond third  : emission mean={hi.mean():.1f} nm (n={len(hi)})")
        print(f"  -> {'shorter bond blueshifts' if lo.mean() < hi.mean() else 'longer bond blueshifts'} "
              f"(expected: shorter->blue)")


if __name__ == "__main__":
    main()
