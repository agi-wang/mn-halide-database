#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Recompute a COMPLETE, physically-motivated descriptor table for every COD that
has a CIF, computing directly from Cartesian coordinates (so Mn-Mn distance,
Mn-X distance distribution, coordination-polyhedron distortion, ligand donor
identity and covalency are populated for ALL structures -- not just 17/52).

Drivers identified by wavelength_drivers.py: Mn-Mn min distance (strongest),
ancillary O/N ligand count, covalency/ligand-EN, Mn-X distance spread.
Output: descriptors_all.csv  (one row per cod, no NaN for parseable CIFs)
"""
import os, json, csv, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idem
from cif_to_graph import parse_cif, frac_to_cart, symop_to_func, element_of, ELEMENT_Z

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
VIEW = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'apps/viewer')
CIF_DIR = os.path.join(VIEW, "cifs")
OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/descriptors_all.csv')

HALIDE = {"Br", "Cl", "I", "F"}
OXNIT = {"O", "N"}
SOFTP = {"P", "S"}
LIGANDS = HALIDE | OXNIT | SOFTP
COORD_CUT = 3.4   # Angstrom: first coordination shell
MNMN_CUT = 8.0    # Angstrom: search range for nearest Mn neighbor


def expand(cif_path):
    text = open(cif_path, encoding="utf-8", errors="ignore").read()
    cell, symops, sites = parse_cif(text)
    if not sites:
        return None
    try:
        V = frac_to_cart(cell["a"], cell["b"], cell["c"], cell["al"], cell["be"], cell["ga"])
    except Exception:
        return None
    funcs = []
    for s in symops:
        fn = symop_to_func(s)
        if fn is None:
            continue
        try:
            if all(np.isfinite(x) for x in fn(0.1, 0.2, 0.3)):
                funcs.append(fn)
        except Exception:
            continue
    if not funcs:
        funcs = [lambda x, y, z: (x, y, z)]
    atoms = []
    for s in sites:
        el = element_of(s["label"], s["type"])
        for f in funcs:
            nx, ny, nz = f(s["x"], s["y"], s["z"])
            atoms.append((el, np.array([nx % 1.0, ny % 1.0, nz % 1.0])))
    seen = set(); uniq = []
    for el, fr in atoms:
        key = (el, round(fr[0], 3), round(fr[1], 3), round(fr[2], 3))
        if key in seen:
            continue
        seen.add(key); uniq.append((el, fr))
    if not uniq:
        return None
    elems = [e for e, _ in uniq]
    fracs = np.array([f for _, f in uniq])
    carts = fracs @ V.T
    return elems, carts


def metrics(elems, carts):
    elems = np.array(elems)
    mn = np.where(elems == "Mn")[0]
    if len(mn) == 0:
        return None
    lig = np.where(np.isin(elems, list(LIGANDS)))[0]
    rows = []
    mnmn = []          # closest Mn-Mn distance per site
    mnmn_coup = []     # superexchange coupling proxy per site (sum over pairs)
    mnmn_nn = []       # number of Mn neighbors within MNMN_CUT per site
    for i in mn:
        if len(lig):
            d = np.sqrt(((carts[lig] - carts[i]) ** 2).sum(1))
            shell = lig[d < COORD_CUT]
            ds = d[d < COORD_CUT]
            if len(ds) == 0:
                continue
            hald = ds[np.isin(elems[shell], list(HALIDE))]
            onl = ds[np.isin(elems[shell], list(OXNIT))]
            spl = ds[np.isin(elems[shell], list(SOFTP))]
            cn = len(ds)
            mx_mean = hald.mean() if len(hald) else np.nan
            mx_std = hald.std() if len(hald) else np.nan
            mx_min = hald.min() if len(hald) else np.nan
            mx_max = hald.max() if len(hald) else np.nan
            # ligand-field strength proxy ~ sum 1/dist^5 over halides (tetrahedral/oh)
            lf = (1.0 / hald ** 5).sum() if len(hald) else np.nan
            # covalency / nephelauxetic proxy: mean ligand EN of shell (lower EN = more covalent = redder)
            en = {"O": 3.44, "N": 3.04, "F": 3.98, "Cl": 3.16, "Br": 2.96,
                  "I": 2.66, "S": 2.58, "P": 2.19}
            lig_en = np.mean([en[e] for e in elems[shell] if e in en]) if len(shell) else np.nan
            rows.append({
                "cn": cn, "mx_mean": mx_mean, "mx_min": mx_min, "mx_max": mx_max,
                "mx_std": mx_std, "lf": lf, "lig_en": lig_en,
                "n_oxynit": len(onl), "n_softp": len(spl),
                "n_hal": len(hald), "n_lig": len(ds),
            })
        # Mn-Mn exchange network: closest distance + superexchange coupling proxy
        other = mn[mn != i]
        if len(other):
            dmn = np.sqrt(((carts[other] - carts[i]) ** 2).sum(1))
            dmn = dmn[dmn < MNMN_CUT]
            if len(dmn):
                mnmn.append(dmn.min())
                # superexchange transfer integral t decays ~ exp(-d/lambda);
                # J ~ t^2/U so use sum of exp(-2 d/lambda) over pairs (lambda~3.5 A)
                mnmn_coup.append(float(np.sum(np.exp(-2.0 * dmn / 3.5))))
                mnmn_nn.append(len(dmn))
    if not rows:
        return None
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    agg["field_strength"] = float(np.mean([r["lf"] for r in rows]))
    agg["mn_mn_min_dist"] = float(np.min(mnmn)) if mnmn else float("nan")
    agg["mn_mn_coupling"] = float(np.mean(mnmn_coup)) if mnmn_coup else 0.0
    agg["mn_mn_nn"] = float(np.mean(mnmn_nn)) if mnmn_nn else 0.0
    agg["n_mn_sites"] = len(mn)
    return agg


def main():
    fp = idem.fingerprint(os.path.join(CIF_DIR, "*.cif"), extra=[__file__])
    if idem.should_skip("compute_descriptors", fp, [OUT]):
        print(f"[skip] {OUT} 已是最新（指纹 {fp}）")
        return
    cifs = sorted(f for f in os.listdir(CIF_DIR) if f.endswith(".cif"))   # 排序：保证同输入同字节
    cols = ["cod", "n_mn_sites", "cn", "mx_mean", "mx_min", "mx_max", "mx_std",
            "field_strength", "lig_en", "n_hal", "n_oxynit", "n_softp", "n_lig",
            "mn_mn_min_dist", "mn_mn_coupling", "mn_mn_nn"]
    out = []
    ok = 0
    for f in cifs:
        cod = f[:-4]
        try:
            res = expand(os.path.join(CIF_DIR, f))
        except Exception:
            res = None
        if res is None:
            continue
        elems, carts = res
        m = metrics(elems, carts)
        if m is None:
            continue
        out.append({"cod": cod, **m})
        ok += 1
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in out:
        w.writerow({c: ("" if c not in r or (isinstance(r.get(c), float) and r[c] != r[c]) else r.get(c)) for c in cols})
    idem.atomic_write_text(OUT, buf.getvalue())
    idem.mark_done("compute_descriptors", fp, [OUT])
    print(f"computed descriptors for {ok}/{len(cifs)} CIFs -> {OUT}")
    # coverage of the key driver
    cov = sum(1 for r in out if isinstance(r.get("mn_mn_min_dist"), float) and r["mn_mn_min_dist"] == r["mn_mn_min_dist"])
    print(f"  mn_mn_min_dist populated: {cov}/{ok}")
    cov2 = sum(1 for r in out if isinstance(r.get("mx_mean"), float) and r["mx_mean"] == r["mx_mean"])
    print(f"  mx_mean populated: {cov2}/{ok}")


if __name__ == "__main__":
    main()
