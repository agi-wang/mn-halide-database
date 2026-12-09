#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adding physics CONSTRAINTS ("limitations") to break the isolated-Mn ceiling.

Tiers (all under leakage-controlled grouped-by-formula CV, Br family):
  T0 LIT          : baseline (literature beta/dq10 physics) -> reproduces +0.237 em / +0.399 plqy
  T1 +Dq/B        : add Tanabe-Sugano prior feature  dq10_aom / (beta*B0)   (d5 energy ~ Dq/B)
  T2 +monotone    : XGBoost monotone_constraints from mechanism signs
                    energy: beta+, dq10+, coup-
                    plqy  : beta-, ligand_en_mean-, n_oxynit_lig-
  T3 +clip        : hard physical bounds  emission in [400,800]nm, plqy in [0,100]
  T4 +all         : Dq/B + monotone + clip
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
import pandas as pd
import xgboost as xgb
from collections import defaultdict

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')
OLD = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/cif_descriptors.csv')
NEW = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/descriptors_all.csv')
PHYS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/descriptors_physics.csv')
B0 = 960.0
EM_MIN_CM, EM_MAX_CM = 1e7 / 800.0, 1e7 / 400.0

OLD_COLS = ["n_mn_sites", "mn_cn_mean", "mn_cn_max", "mn_x_dist_mean",
            "mn_x_dist_min", "mn_x_dist_max", "mn_x_dist_std", "halo_dist_mean",
            "ligand_en_mean", "mn_x_cov", "lf_score", "n_halide_lig",
            "n_oxynit_lig", "n_carbon_lig", "mn_mn_min_dist",
            "has_br", "has_cl", "has_i", "has_f"]
CRUDE = ["has_nb", "coup", "soft", "mxmiss"]
LIT = ["beta", "betar", "dq10", "edd", "nn"]
BASE_COLS = OLD_COLS + CRUDE + LIT          # 28
ALL_COLS = BASE_COLS + ["dq_over_b"]         # 29
HAS_NB_COL = "has_nb"
HALIDE_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def family_of(g):
    s = {m.group(1) for m in HALIDE_RE.finditer(g.get("formula") or "")
         if m.group(1) in ("Br", "Cl", "I", "F")}
    return next(iter(s)) if len(s) == 1 else ("mixed" if s else "none")


def fnum(r, c):
    try:
        v = float(r[c]); return v if v == v else float("nan")
    except (TypeError, ValueError, KeyError):
        return float("nan")


def r2(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ss = np.sum((a - b) ** 2); st = np.sum((a - a.mean()) ** 2)
    return 1 - ss / st if st > 0 else float("nan")


def grp_cv(X, y, fm, folds=5, seed=0, mono=None, clip=None):
    rng = random.Random(seed); n = len(y)
    gd = defaultdict(list)
    for i in range(n):
        gd[fm[i]].append(i)
    gl = list(gd.values()); rng.shuffle(gl); fo = {}
    for gi, g in enumerate(gl):
        for i in g:
            fo[i] = gi % folds
    ap = []; aa = []; fr = []
    for k in range(folds):
        te = [i for i in range(n) if fo[i] == k]
        tr = [i for i in range(n) if fo[i] != k]
        if not te:
            continue
        kw = dict(n_estimators=300, max_depth=4, learning_rate=0.05,
                  subsample=0.9, colsample_bytree=0.9, random_state=seed)
        if mono:
            kw["monotone_constraints"] = mono
        m = xgb.XGBRegressor(**kw)
        m.fit(X.iloc[tr], y[tr]); p = m.predict(X.iloc[te])
        if clip is not None:
            p = np.clip(p, clip[0], clip[1])
        ap.extend(p); aa.extend(y[te]); fr.append(r2(y[te], p))
    return r2(aa, ap), np.array(fr)


def mono_vec(target):
    d = {}
    if target == "emission":       # higher energy = bluer
        d["beta"] = 1; d["betar"] = 1; d["dq10"] = 1; d["coup"] = -1
    else:                          # plqy: more covalent (lower beta) -> brighter
        d["beta"] = -1; d["betar"] = -1; d["ligand_en_mean"] = -1; d["n_oxynit_lig"] = -1
    return d


def build():
    with open(GRAPHS, "rb") as f:
        graphs = [g for g in pickle.load(f)["graphs"] if g["n_atoms"] <= 500]
    old = {r["cod_id"]: r for r in csv.DictReader(open(OLD))}
    new = {r["cod"]: r for r in csv.DictReader(open(NEW))}
    phys = {r["cod"]: r for r in csv.DictReader(open(PHYS))}
    return graphs, old, new, phys


def featurize(br, old, new, phys):
    rows = []
    for g in br:
        c = str(g["cod"]); ro = old.get(c); rn = new.get(c); rp = phys.get(c)
        o = [fnum(ro, col) for col in OLD_COLS] if ro else [float("nan")] * len(OLD_COLS)
        nl = fnum(rn, "n_lig"); ns = fnum(rn, "n_softp")
        soft = (ns / nl) if (nl == nl and nl > 0) else 0.0
        mxm = fnum(rn, "mx_mean"); mxmiss = 0.0 if mxm == mxm else 1.0
        cmn = fnum(rn, "mn_mn_min_dist"); has_nb = 1.0 if cmn == cmn else 0.0
        coup = fnum(rn, "mn_mn_coupling") if has_nb else 0.0
        beta = fnum(rp, "beta_avg"); betar = fnum(rp, "beta_refined")
        dq = fnum(rp, "dq10_aom"); edd = fnum(rp, "e_dd_proxy")
        nn = fnum(rp, "mn_mn_nn")
        dqob = (dq / (beta * B0)) if (beta == beta and dq == dq and beta > 0) else float("nan")
        rows.append(o + [has_nb, coup, soft, mxmiss, beta, betar, dq, edd, nn, dqob])
    df = pd.DataFrame(rows, columns=ALL_COLS)
    df = df.fillna(df.mean())          # mean-impute like the rest of the pipeline
    return df


def main():
    graphs, old, new, phys = build()
    for target, label in (("emission_nm", "EMISSION"), ("plqy", "PLQY")):
        br = [g for g in graphs if g.get(target) is not None and family_of(g) == "Br"]
        y = np.array([g[target] for g in br], float)
        yv = (1e7 / y) if target == "emission_nm" else y
        fm = [g["formula"] for g in br]
        Xf = featurize(br, old, new, phys)
        X = Xf[BASE_COLS]
        Xa = Xf[ALL_COLS]
        clip = (EM_MIN_CM, EM_MAX_CM) if target == "emission_nm" else (0.0, 100.0)
        mono = mono_vec(target)

        def run(Xm, tag, mo=None, cl=None):
            rr, ff = grp_cv(Xm, yv, fm, mono=mo, clip=cl)
            print(f"  {tag:30} R2 = {rr:+.3f}")
            return rr

        print(f"\n{'='*70}\n{label}  n={len(br)}  ({'cm^-1' if target=='emission_nm' else '%'})\n{'='*70}")
        r0 = run(X, "T0 LIT (baseline)")
        r1 = run(Xa, "T1 +Dq/B prior")
        r2_ = run(X, "T2 +monotone", mo=mono)
        r3 = run(X, "T3 +clip", cl=clip)
        r4 = run(Xa, "T4 +all (Dq/B+mono+clip)", mo=mono, cl=clip)
        print(f"  -> best Δ vs T0: {max(r0, r1, r2_, r3, r4) - r0:+.3f}")

        iso = [i for i in range(len(br)) if Xf.iloc[i][HAS_NB_COL] == 0.0]
        if len(iso) >= 8:
            fmi = [fm[i] for i in iso]
            print(f"  --- ISOLATED-Mn (n={len(iso)}) ---")
            ri, _ = grp_cv(X.iloc[iso], yv[iso], fmi)
            print(f"  {'T0 LIT':30} R2 = {ri:+.3f}")
            ri4, _ = grp_cv(Xa.iloc[iso], yv[iso], fmi, mono=mono, clip=clip)
            print(f"  {'T4 +all':30} R2 = {ri4:+.3f}   (Δ{ri4-ri:+.3f})")


if __name__ == "__main__":
    main()
