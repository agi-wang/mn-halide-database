#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick XGBoost sanity check on the Mn-with-structure dataset.

Targets (the two PhosIrDesign modeling objectives):
  - PLQY  (regression, %)
  - emission wavelength nm (regression)

Features are taken straight from mn_all_master.csv (extracted, text-derived):
  numeric : band_gap_ev, excitation_nm, led_wavelength_nm, tga_decomp_temp,
            a, b, c, alpha, beta, gamma, lifetime_raw
  one-hot : halide, coordination, crystal_system, stimulus_response, is_mnbr
  code    : space_group (high-cardinality -> integer code)

XGBoost handles NaN natively, so missing values are left as NaN.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import csv, os, re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '')
MASTER = os.path.join(ROOT, "02_extracted/mn_all_master.csv")
OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
RES = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/xgb_quick_results.txt')
IMP = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/xgb_importance.csv')

NUM = ["band_gap_ev","excitation_nm","led_wavelength_nm","tga_decomp_temp",
       "a","b","c","alpha","beta","gamma","lifetime_raw"]
ONEHOT = ["halide","coordination","crystal_system","stimulus_response","is_mnbr"]
CODE = ["space_group"]

df = pd.read_csv(MASTER)

def to_num(s):
    try:
        return float(s)
    except:
        return np.nan

for c in NUM:
    df[c] = df[c].map(to_num)
df["is_mnbr"] = df["is_mnbr"].astype(int)

# build feature columns
feat_cols = []
X = pd.DataFrame(index=df.index)
for c in NUM:
    X[c] = df[c]
    feat_cols.append(c)
for c in ONEHOT:
    d = pd.get_dummies(df[c].astype(str).fillna("NA"), prefix=c)
    X = pd.concat([X, d], axis=1)
    feat_cols.extend(d.columns.tolist())
for c in CODE:
    # integer code by frequency; NaN -> -1
    vc = df[c].astype(str).fillna("NA")
    codes = {v:(i+1) for i,v in enumerate(vc.value_counts().index)}
    X[c+"_code"] = vc.map(lambda v: codes.get(v, -1))
    feat_cols.append(c+"_code")

X = X.astype(float)

def run_target(name, target_series, test_size=0.2, seed=42, nfold=5):
    y = target_series.map(to_num)
    mask = y.notna() & X.notna().all(axis=1)  # drop rows with any NaN feature for clean CV
    # NOTE: XGBoost tolerates NaN, but to keep CV folds comparable we keep
    # rows that have a valid target; features may still contain NaN.
    mask = y.notna()
    Xs = X.loc[mask]; ys = y.loc[mask]
    print(f"\n=== Target: {name}  (n={len(ys)}) ===")
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, test_size=test_size,
                                          random_state=seed)
    model = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9,
                             reg_lambda=1.0, random_state=seed, n_jobs=-1)
    model.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
    pred = model.predict(Xte)
    r2 = r2_score(yte, pred); mae = mean_absolute_error(yte, pred)
    rmse = mean_squared_error(yte, pred)**0.5
    # CV
    cv = cross_val_score(model, Xs, ys, cv=KFold(nfold, shuffle=True, random_state=seed),
                         scoring="r2")
    print(f"  holdout test: R2={r2:.3f}  MAE={mae:.2f}  RMSE={rmse:.2f}")
    print(f"  {nfold}-fold CV R2: mean={cv.mean():.3f}  std={cv.std():.3f}")
    imp = (pd.DataFrame({"feature":feat_cols,
                         "gain":model.feature_importances_})
             .sort_values("gain", ascending=False).head(12))
    print("  top features (gain):")
    for _, row in imp.iterrows():
        print(f"    {row['feature']:<28} {row['gain']:.4f}")
    return {"target":name, "n":len(ys), "test_r2":r2, "mae":mae, "rmse":rmse,
            "cv_r2_mean":cv.mean(), "cv_r2_std":cv.std()}, imp

results = []
imp_frames = []
for tgt in ["plqy_pct", "emission_nm"]:
    res, imp = run_target(tgt, df[tgt])
    results.append(res)
    imp_frames.append(imp.assign(target=tgt))

pd.concat(imp_frames).to_csv(IMP, index=False)

with idem.atomic_text(RES) as f:
    f.write("XGBoost quick run on Mn-with-structure dataset\n")
    f.write(f"features: {len(feat_cols)}\n")
    for r in results:
        f.write(f"\n[{r['target']}] n={r['n']}  test_R2={r['test_r2']:.3f}  "
                f"MAE={r['mae']:.2f}  RMSE={r['rmse']:.2f}  "
                f"CV_R2={r['cv_r2_mean']:.3f}±{r['cv_r2_std']:.3f}\n")

print(f"\nSaved: {RES}\nSaved: {IMP}")
