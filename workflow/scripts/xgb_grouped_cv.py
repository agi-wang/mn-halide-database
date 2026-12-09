#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fair head-to-head: XGBoost under the SAME leakage-controlled (grouped-by-formula)
CV that we now require for the GNN. Uses ALL 19 geometric descriptors from
cif_descriptors.csv so XGBoost gets its best shot.

Compares:
  - XGBoost  random-split       (reference; the original -0.13 was on this)
  - XGBoost  grouped-by-formula (honest, leakage-controlled)
  - GNN      grouped-by-formula (from gnn_train.py: emission ~0.31, plqy ~0.36)
"""
# [idem] 统一随机种子
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
try:
    import idem
    idem.seed_everything()
except Exception:
    pass
import os, pickle, csv, json, random, re
import numpy as np
import xgboost as xgb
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


def grouped_cv_xgb(X, y, groups, folds=5, seed=0, group_key=None):
    from collections import defaultdict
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
    pooled = r2_score(all_a, all_p)
    return pooled, np.array(fold_r2s)


def main():
    with open(GRAPHS, "rb") as f:
        data = pickle.load(f)
    graphs = [g for g in data["graphs"] if g["n_atoms"] <= 500]
    desc = load_desc()

    for target in ("emission_nm", "plqy"):
        br = [g for g in graphs if g.get(target) is not None and family_of(g) == "Br"]
        # build feature matrix
        rows, yv, fm = [], [], []
        for g in br:
            d = desc.get(str(g["cod"]))
            if d is None:
                continue
            feat = []
            ok = True
            for c in DESC_COLS:
                try:
                    v = float(d[c])
                except (TypeError, ValueError):
                    v = float("nan")
                if np.isnan(v):
                    ok = False  # will impute later; placeholder
                feat.append(v)
            rows.append(feat); yv.append(g[target]); fm.append(g["formula"])
        X = np.array(rows, float); y = np.array(yv, float)
        # impute column means
        mu = np.nanmean(X, 0)
        X = np.where(np.isnan(X), mu, X)
        have = int(np.sum(~np.isnan(np.array(rows, float)).any(1)))
        print(f"\n=== {target}: Br n={len(br)} | with descriptors n={len(rows)} "
              f"(fully-populated {have}) ===")
        r_rand = grouped_cv_xgb(X, y, None, group_key=None)
        r_grp = grouped_cv_xgb(X, y, None, group_key=fm)
        print(f"  XGBoost random-split        CV R2 = {r_rand[0]:+.3f}  "
              f"folds={list(np.round(r_rand[1],2))}")
        print(f"  XGBoost LEAKAGE-CONTROLLED  CV R2 = {r_grp[0]:+.3f}  "
              f"folds={list(np.round(r_grp[1],2))}")
        print(f"  (GNN LEAKAGE-CONTROLLED ref: emission ~0.31, plqy ~0.36)")


if __name__ == "__main__":
    main()
