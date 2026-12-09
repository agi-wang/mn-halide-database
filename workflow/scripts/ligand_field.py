#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Physics-based wavelength predictor: compute the ligand-field splitting 10Dq
directly from the CARTESIAN ligand geometry via an Angular-Overlap Model (AOM),
rather than using crude proxies (mean bond length, Sigma 1/dist^5).

WHY this is the right lever (see wavelength_mechanism.py):
  - within the dominant isolated-Mn(II) d-d population (47/52 labeled Br),
    coarse geometric descriptors give R2 ~ 0. The d-d emission energy is set by
    the actual e_g / t2g splitting (10Dq) which depends on the ANGULAR
    distribution of ligands, NOT the mean bond length. A point-charge / AOM
    calculation from the real ligand coordinates recovers that angular detail.
  - For HS d5 Mn(II), E(^4T1(^4G) -> ^6A1) ~ 10Dq (to first order). So emission
    frequency (cm^-1) should track computed 10Dq.

This script:
  1. For each labeled Br structure, expand the CIF, find Mn sites + ligands,
     compute 10Dq (AOM, sigma+pi) per Mn and average over sites.
  2. Correlate computed 10Dq with observed emission (cm^-1) and PLQY.
  3. Compare against the crude field_strength proxy from descriptors_all.csv.
  4. Build an XGBoost using 10Dq + Mn-Mn coupling features, grouped CV, and
     compare to the previous COMBINED baseline (emission 0.237 / plqy 0.330).

NOTE: AOM e_sigma / e_pi values are literature-relative (cm^-1). Absolute scale
is approximate; we care about RELATIVE 10Dq across structures (for correlation
and ranking), which is robust to the global scale factor.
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
from compute_descriptors import expand

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')
NEW = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/descriptors_all.csv')
CIF_DIR = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'apps/viewer'), "cifs")
HALIDE_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
COORD_CUT = 3.4

# AOM donor strengths (relative cm^-1, sigma). Tuned to rough literature order:
# hard O > N > F > Cl > Br > I ; soft S/P lower. pi ~ 0.2*sigma for halides/O/N.
E_SIGMA = {"O": 8500, "N": 6500, "F": 8000, "Cl": 5200, "Br": 4200,
           "I": 3000, "S": 4200, "P": 4800, "C": 5000}
E_PI = {"O": 1500, "N": 1200, "F": 800, "Cl": 700, "Br": 600,
        "I": 500, "S": 1500, "P": 1000, "C": 1000}
HALIDE = {"Br", "Cl", "I", "F"}
OXNIT = {"O", "N"}
SOFTP = {"P", "S"}
# NOTE: deliberately EXCLUDE carbon. In this halide-centric MnBr set the Mn is
# coordinated by halides / O / N / S / P; carbon atoms that fall within COORD_CUT
# are organic-cation / counterion atoms (non-coordinating) and would contaminate
# the ligand-field sum. (We confirmed n_carbon_lig == 0 for the labeled set.)
LIG = HALIDE | OXNIT | SOFTP


def family_of(g):
    s = {m.group(1) for m in HALIDE_RE.finditer(g.get("formula") or "")
         if m.group(1) in ("Br", "Cl", "I", "F")}
    return next(iter(s)) if len(s) == 1 else ("mixed" if s else "none")


# d-orbital angular functions (sign irrelevant; we square them)
def d_angular(ux, uy, uz):
    z2 = 3 * uz * uz - 1.0
    x2y2 = ux * ux - uy * uy
    xy = ux * uy
    xz = ux * uz
    yz = uy * uz
    return np.array([z2, x2y2, xy, xz, yz])  # eg=(z2,x2y2), t2g=(xy,xz,yz)


def compute_10dq(elems, carts):
    elems = np.array(elems)
    mn = np.where(elems == "Mn")[0]
    if len(mn) == 0:
        return None
    lig = np.where(np.isin(elems, list(LIG)))[0]
    if len(lig) == 0:
        return None
    dqs = []
    for i in mn:
        d = np.sqrt(((carts[lig] - carts[i]) ** 2).sum(1))
        mask = d < COORD_CUT
        if mask.sum() == 0:
            continue
        eng = np.zeros(5)
        for j, dl in zip(np.where(mask)[0], d[mask]):
            el = elems[lig[j]]
            if el not in E_SIGMA:
                continue
            u = (carts[lig[j]] - carts[i]) / dl
            ang = d_angular(*u)
            # sigma: full overlap with z2/x2y2 (eg) and pi with xy/xz/yz (t2g)
            sig = E_SIGMA[el]
            pi = E_PI[el]
            # eg orbitals get sigma; t2g orbitals get pi (for pi-donors)
            eng[0] += sig * ang[0] ** 2   # z2
            eng[1] += sig * ang[1] ** 2   # x2y2
            eng[2] += pi * ang[2] ** 2    # xy
            eng[3] += pi * ang[3] ** 2    # xz
            eng[4] += pi * ang[4] ** 2    # yz
        eg = (eng[0] + eng[1]) / 2.0
        t2g = (eng[2] + eng[3] + eng[4]) / 3.0
        dq10 = eg - t2g
        dqs.append(dq10)
    if not dqs:
        return None
    return float(np.mean(dqs))


def fnum(r, c):
    try:
        v = float(r[c]); return v if v == v else float("nan")
    except (TypeError, ValueError, KeyError):
        return float("nan")


def grouped_cv_xgb(X, y, folds=5, seed=0, group_key=None):
    rng = random.Random(seed)
    n = len(y)
    if group_key is None:
        idx = list(range(n)); rng.shuffle(idx)
        fold_sz = n // folds; fold_of = {}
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
        gl = list(gd.values()); rng.shuffle(gl); fold_of = {}
        for gi, g in enumerate(gl):
            f = gi % folds
            for i in g:
                fold_of[i] = f
    all_p, all_a, fr = [], [], []
    for k in range(folds):
        test = [i for i in range(n) if fold_of[i] == k]
        train = [i for i in range(n) if fold_of[i] != k]
        if not test:
            continue
        m = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9, random_state=seed)
        m.fit(X[train], y[train]); p = m.predict(X[test])
        all_p.extend(p); all_a.extend(y[test]); fr.append(r2_score(y[test], p))
    return r2_score(all_a, all_p), np.array(fr)


def corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b)); a, b = a[m], b[m]
    if len(a) < 4:
        return float("nan"), len(a)
    pr = np.corrcoef(a, b)[0, 1]
    return pr, len(a)


def main():
    with open(GRAPHS, "rb") as f:
        data = pickle.load(f)
    graphs = [g for g in data["graphs"] if g["n_atoms"] <= 500]
    newd = {}
    with open(NEW) as f:
        for r in csv.DictReader(f):
            newd[r["cod"]] = r

    for target, label in (("emission_nm", "EMISSION"), ("plqy", "PLQY")):
        br = [g for g in graphs if g.get(target) is not None and family_of(g) == "Br"]
        print(f"\n{'='*70}\n{label}: Br n={len(br)}\n{'='*70}")

        dq10s, ys, fms, crude, coup = [], [], [], [], []
        for g in br:
            cod = str(g["cod"]); fpath = os.path.join(CIF_DIR, cod + ".cif")
            dq = None
            if os.path.exists(fpath):
                try:
                    res = expand(fpath)
                    if res is not None:
                        dq = compute_10dq(*res)
                except Exception:
                    dq = None
            rn = newd.get(cod)
            cr = fnum(rn, "field_strength") if rn is not None else float("nan")
            cmn = fnum(rn, "mn_mn_min_dist") if rn is not None else float("nan")
            has_nb = 1.0 if (cmn == cmn) else 0.0
            dq10s.append(dq if dq == dq else float("nan"))
            ys.append(g[target]); fms.append(g["formula"])
            crude.append(cr); coup.append(has_nb)

        yv = np.array(ys, float)
        # emission -> cm^-1 for physics comparison
        if target == "emission_nm":
            ycm = 1e7 / yv
        else:
            ycm = yv

        print(f"\n--- computed 10Dq (AOM) coverage: "
              f"{int(np.sum([d==d for d in dq10s]))}/{len(br)} ---")
        rp, np_ = corr(dq10s, ycm)
        rc, nc = corr(crude, ycm)
        print(f"  CORRELATION with target (cm^-1):")
        print(f"    computed 10Dq (AOM, angular) : Pearson r = {rp:+.3f}  (n={np_})")
        print(f"    crude field_strength proxy   : Pearson r = {rc:+.3f}  (n={nc})")
        # sign check: higher 10Dq should -> higher cm^-1 (bluer) -> positive r
        print(f"    (expect POSITIVE: higher 10Dq -> bluer -> higher cm^-1)")

        # XGBoost with 10Dq + coupling
        X = np.column_stack([
            np.array([d if d == d else np.nanmean([x for x in dq10s if x == x]) for d in dq10s]),
            np.array(coup, float),
            np.array([fnum(newd.get(str(g['cod'])), 'mn_mn_coupling') if fnum(newd.get(str(g['cod'])), 'mn_mn_coupling')==fnum(newd.get(str(g['cod'])), 'mn_mn_coupling') and coup[i] else 0.0 for i,g in enumerate(br)]),
        ])
        # fill remaining nan
        mu = np.nanmean(X, 0); X = np.where(np.isnan(X), mu, X)
        if target == "emission_nm":
            yuse = ycm
        else:
            yuse = yv
        r_rand, fr = grouped_cv_xgb(X, yuse, group_key=None)
        r_grp, fg = grouped_cv_xgb(X, yuse, group_key=fms)
        print(f"\n--- XGBoost(computed 10Dq + coupling), grouped-by-formula CV ---")
        print(f"    target units: {'cm^-1' if target=='emission_nm' else '%'}")
        print(f"    random  R2 = {r_rand:+.3f}")
        print(f"    grouped R2 = {r_grp:+.3f}  folds={list(np.round(fg,2))}")
        print(f"    (previous COMBINED baseline grouped: emission 0.237 / plqy 0.330)")


if __name__ == "__main__":
    main()
