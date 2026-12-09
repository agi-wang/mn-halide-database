#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mechanism-separated re-test of the wavelength / PLQY predictors.

HYPOTHESIS (from wavelength_predictor_v2): the honest ~0.3 ceiling is NOT a
feature problem -- it is because the Br labeled set MIXES luminescence
mechanisms:
  - inorganic Mn-halide/oxide (Mn-centered d-d, the phosphor-relevant case)
  - organometallic Mn(II) complexes (phosphines, C-ligands) whose emission is
    ligand-centered / Mn->L charge-transfer, a DIFFERENT physics.

If we split by mechanism and train WITHIN each subset under the same
leakage-controlled (grouped-by-formula) CV, the inorganic d-d subset should
break past the mixed-set ceiling. That tells us the ceiling is mechanism
mixing, and points to the right next step (more d-d labels, not more features).

Also tags isolated (single-Mn) vs coupled (>=2 Mn sites) to confirm the
Mn-Mn exchange knob is invisible for the 47/52 isolated majority.
"""
# [idem] 统一随机种子
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
try:
    import idem
    idem.seed_everything()
except Exception:
    pass
import os, pickle, csv, re, random
import numpy as np
import xgboost as xgb
from gnn_train import r2_score
from collections import defaultdict

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')
NEW = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/descriptors_all.csv')
OLD = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/cif_descriptors.csv')
HALIDE_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

OLD_COLS = ["n_mn_sites", "mn_cn_mean", "mn_cn_max", "mn_x_dist_mean",
            "mn_x_dist_min", "mn_x_dist_max", "mn_x_dist_std", "halo_dist_mean",
            "ligand_en_mean", "mn_x_cov", "lf_score", "n_halide_lig",
            "n_oxynit_lig", "n_carbon_lig", "mn_mn_min_dist",
            "has_br", "has_cl", "has_i", "has_f"]
NEW_BASE = ["n_mn_sites", "cn", "mx_mean", "mx_min", "mx_max", "mx_std",
            "field_strength", "lig_en", "n_hal", "n_oxynit", "n_softp",
            "n_lig", "mn_mn_min_dist", "mn_mn_coupling", "mn_mn_nn"]


def family_of(g):
    s = {m.group(1) for m in HALIDE_RE.finditer(g.get("formula") or "")
         if m.group(1) in ("Br", "Cl", "I", "F")}
    return next(iter(s)) if len(s) == 1 else ("mixed" if s else "none")


def load_new():
    d = {}
    with open(NEW) as f:
        for r in csv.DictReader(f):
            d[r["cod"]] = r
    return d


def load_old():
    d = {}
    with open(OLD) as f:
        for r in csv.DictReader(f):
            d[r["cod_id"]] = r
    return d


def fnum(r, c):
    try:
        v = float(r[c])
        return v if v == v else float("nan")
    except (TypeError, ValueError, KeyError):
        return float("nan")


def grouped_cv_xgb(X, y, groups, folds=5, seed=0, group_key=None):
    rng = random.Random(seed)
    n = len(y)
    if group_key is None:
        idx = list(range(n)); rng.shuffle(idx)
        fold_sz = n // folds
        fold_of = {}
        for k in range(folds):
            for i in idx[k * fold_sz:(k + 1) * fold_sz]:
                fold_of[i] = k
        rem = idx[folds * fold_sz:]
        for j, i in enumerate(rem):
            fold_of[i] = j % folds
    else:
        gd = defaultdict(list)
        for i in range(n):
            gd[group_key[i]].append(i)
        gl = list(gd.values()); rng.shuffle(gl)
        fold_of = {}
        for gi, g in enumerate(gl):
            f = gi % folds
            for i in g:
                fold_of[i] = f
    all_p, all_a = [], []
    fold_r2s = []
    for k in range(folds):
        test = [i for i in range(n) if fold_of[i] == k]
        train = [i for i in range(n) if fold_of[i] != k]
        if not test:
            continue
        m = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9, random_state=seed)
        m.fit(X[train], y[train])
        p = m.predict(X[test])
        all_p.extend(p); all_a.extend(y[test])
        fold_r2s.append(r2_score(y[test], p))
    return r2_score(all_a, all_p), np.array(fold_r2s)


def build_combined(g, newd, oldd):
    # OLD19 imputed
    r = oldd.get(str(g["cod"]))
    if r is None:
        Xo = [float("nan")] * len(OLD_COLS)
    else:
        Xo = [fnum(r, c) for c in OLD_COLS]
    # new physics features
    rn = newd.get(str(g["cod"]))
    if rn is None:
        phys = [float("nan")] * 4
    else:
        has_nb = 1.0 if (rn.get("mn_mn_min_dist") not in (None, "") and
                         fnum(rn, "mn_mn_min_dist") == fnum(rn, "mn_mn_min_dist")) else 0.0
        nl = fnum(rn, "n_lig"); ns = fnum(rn, "n_softp")
        soft_frac = (ns / nl) if (nl == nl and nl > 0) else 0.0
        mxm = fnum(rn, "mx_mean")
        mx_missing = 0.0 if mxm == mxm else 1.0
        phys = [has_nb, fnum(rn, "mn_mn_coupling") if has_nb else 0.0, soft_frac, mx_missing]
    return list(Xo) + phys


def tag_coupling(g, newd):
    rn = newd.get(str(g["cod"]))
    if rn is None:
        return "isolated"
    d = rn.get("mn_mn_min_dist")
    if d not in (None, "") and fnum(rn, "mn_mn_min_dist") == fnum(rn, "mn_mn_min_dist"):
        return "coupled"          # >=1 Mn neighbor within 8 A -> exchange/dimer active
    return "isolated"             # single isolated Mn site


def tag_coord(g, newd):
    rn = newd.get(str(g["cod"]))
    cn = fnum(rn, "cn") if rn is not None else float("nan")
    if cn != cn:
        return "unknown"
    return "lowcoord" if cn < 5 else "highcoord"


def main():
    with open(GRAPHS, "rb") as f:
        data = pickle.load(f)
    graphs = [g for g in data["graphs"] if g["n_atoms"] <= 500]
    newd = load_new(); oldd = load_old()

    for target, label in (("emission_nm", "EMISSION (nm)"), ("plqy", "PLQY (%)")):
        br = [g for g in graphs if g.get(target) is not None and family_of(g) == "Br"]
        y = np.array([g[target] for g in br], float)
        fm = [g["formula"] for g in br]
        Xc = np.array([build_combined(g, newd, oldd) for g in br], float)
        mu = np.nanmean(Xc, 0); Xc = np.where(np.isnan(Xc), mu, Xc)

        # coupling + coordination tags
        coup = [tag_coupling(g, newd) for g in br]
        coord = [tag_coord(g, newd) for g in br]
        ncoup = int(np.sum([c == "coupled" for c in coup]))

        print(f"\n{'='*72}\n{label}: Br n={len(br)}\n{'='*72}")
        # descriptive stats per split
        print("\n--- split composition (mean / std / n) ---")
        for name, tag in (("coupled(Mn-Mn)", coup), ("low-coord(<5)", coord),
                          ("high-coord(>=5)", coord)):
            pass
        for mk in ("coupled", "isolated"):
            m = np.array([coup[i] == mk for i in range(len(br))])
            if m.sum():
                print(f"  {mk:12} emission {y[m].mean():7.1f} ± {y[m].std():6.1f} nm   n={int(m.sum())}")
        for mk in ("lowcoord", "highcoord", "unknown"):
            m = np.array([coord[i] == mk for i in range(len(br))])
            if m.sum():
                print(f"  {mk:12} emission {y[m].mean():7.1f} ± {y[m].std():6.1f} nm   n={int(m.sum())}")

        # FULL mixed-set reference
        rf, ff = grouped_cv_xgb(Xc, y, None, group_key=fm)
        print(f"\n--- grouped-by-formula CV R2 (COMBINED features) ---")
        print(f"  FULL mixed set            : {rf:+.3f}  folds={list(np.round(ff,2))}")

        # within coupling class
        for mk in ("coupled", "isolated"):
            sel = [i for i in range(len(br)) if coup[i] == mk]
            if len(sel) < 5:
                print(f"  {mk:12} (n={len(sel)}): too few for robust CV")
                continue
            grps = set(fm[i] for i in sel)
            folds = max(2, min(5, len(grps)))
            Xi = Xc[sel]; yi = y[sel]; fmi = [fm[i] for i in sel]
            r, f = grouped_cv_xgb(Xi, yi, None, folds=folds, group_key=fmi)
            print(f"  {mk:12} (n={len(sel)}, folds={folds}): {r:+.3f}  folds={list(np.round(f,2))}")

        # within coordination class
        for mk in ("lowcoord", "highcoord"):
            sel = [i for i in range(len(br)) if coord[i] == mk]
            if len(sel) < 5:
                print(f"  {mk:12} (n={len(sel)}): too few for robust CV")
                continue
            grps = set(fm[i] for i in sel)
            folds = max(2, min(5, len(grps)))
            Xi = Xc[sel]; yi = y[sel]; fmi = [fm[i] for i in sel]
            r, f = grouped_cv_xgb(Xi, yi, None, folds=folds, group_key=fmi)
            print(f"  {mk:12} (n={len(sel)}, folds={folds}): {r:+.3f}  folds={list(np.round(f,2))}")


if __name__ == "__main__":
    main()
