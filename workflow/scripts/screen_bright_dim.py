#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SCREEN for the ONE thing that IS predictable: PLQY "bright vs dim".

Finding (see predictability_probe / build_report): exact emission & exact PLQY are
variance-limited and NOT predictable (multi-seed grouped-CV R2 ~0.12 / ~0.03;
emission colour classification is at chance). BUT the COARSE task "is this candidate
a bright phosphor (PLQY >= 50%)?" IS reliably predictable: balanced accuracy
~0.75 (chance 0.5), robust for thresholds 20-60%.

This script trains a multi-seed ensemble classifier for that binary task and scores
ALL Br structures, emitting P(bright). Honest multi-seed grouped-CV is reported so
the number is not a lucky split.

Output: screen_bright_dim.csv  (cod, formula, p_bright, n_bright_votes, tier)
"""
# [idem] 统一随机种子
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
try:
    import idem
    idem.seed_everything()
except Exception:
    pass
import os, csv
import numpy as np
import pandas as pd
import xgboost as xgb
from collections import Counter, defaultdict
import random
import constrained_model as cm

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/screen_bright_dim.csv')
THRESH = 50.0
N_MODELS = 30
SEEDS = list(range(10))


def folds_of(fm, seed, k=5):
    rng = random.Random(seed)
    gd = defaultdict(list)
    for i in range(len(fm)):
        gd[fm[i]].append(i)
    gl = list(gd.values()); rng.shuffle(gl)
    fo = {}
    for gi, g in enumerate(gl):
        for i in g:
            fo[i] = gi % k
    return fo


def balacc(y, pred):
    a = []
    for c in np.unique(y):
        m = (y == c)
        if m.sum():
            a.append((pred[m] == c).mean())
    return float(np.mean(a))


def main():
    graphs, old, new, phys = cm.build()
    br = [g for g in graphs if cm.family_of(g) == "Br"]
    Xf = cm.featurize(br, old, new, phys)
    X = Xf[cm.BASE_COLS]
    fm_all = [g["formula"] for g in br]

    pl = np.array([g.get("plqy") for g in br], float)
    m = pl == pl
    idx = np.where(m)[0]
    y = (pl[idx] >= THRESH).astype(int)
    Xk = X.iloc[idx].reset_index(drop=True)
    fmk = [fm_all[i] for i in idx]
    print(f"train n={len(y)}  bright(>={THRESH:.0f}%)={y.sum()}  dim={(1-y).sum()}")

    # ---- honest multi-seed grouped CV ----
    accs, bals = [], []
    for s in SEEDS:
        fo = folds_of(fmk, s)
        pred = np.zeros(len(y), int)
        for c in range(5):
            te = [i for i in range(len(y)) if fo[i] == c]
            tr = [i for i in range(len(y)) if fo[i] != c]
            if not te:
                continue
            if len(set(y[tr].tolist())) < 2:
                pred[te] = Counter(y[tr].tolist()).most_common(1)[0][0]
                continue
            mm = xgb.XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                                   subsample=0.9, colsample_bytree=0.9,
                                   random_state=s, eval_metric="logloss")
            mm.fit(Xk.iloc[tr], y[tr]); pred[te] = mm.predict(Xk.iloc[te])
        accs.append((pred == y).mean()); bals.append(balacc(y, pred))
    base = Counter(y.tolist()).most_common(1)[0][1] / len(y)
    print(f"honest grouped-CV over {len(SEEDS)} seeds: acc={np.mean(accs):.3f}±{np.std(accs):.3f} "
          f"(baseline {base:.3f}) | balanced acc={np.mean(bals):.3f}±{np.std(bals):.3f} (chance 0.5)")

    # ---- deploy ensemble on ALL Br ----
    P = []
    votes = np.zeros(len(br), int)
    Xall = X.reset_index(drop=True)
    for kk in range(N_MODELS):
        mm = xgb.XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                               subsample=0.9, colsample_bytree=0.9,
                               random_state=2000 + kk, eval_metric="logloss")
        mm.fit(Xk, y)
        p = mm.predict_proba(Xall)[:, 1]
        P.append(p); votes += (p >= 0.5).astype(int)
    p_bright = np.mean(P, 0)
    vote_frac = votes / N_MODELS

    def tier(i):
        pb, vf = p_bright[i], vote_frac[i]
        if pb >= 0.75 and vf >= 0.8:
            return "A 高置信亮"
        if pb >= 0.5:
            return "B 可能亮"
        return "C 偏暗"

    rows = []
    for i, g in enumerate(br):
        known = g.get("plqy") is not None
        rows.append({
            "cod": g["cod"], "formula": g.get("formula"), "n_atoms": g["n_atoms"],
            "p_bright": round(float(p_bright[i]), 3),
            "vote_frac": round(float(vote_frac[i]), 2),
            "tier": tier(i),
            "actual_plqy": g.get("plqy"),
            "status": "known" if known else "novel",
        })
    cols = ["cod", "formula", "n_atoms", "p_bright", "vote_frac", "tier", "actual_plqy", "status"]
    with idem.atomic_text(OUT, newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"\nwrote {OUT}: {len(rows)} Br structures")
    print("  tier:", dict(Counter(r["tier"] for r in rows)))
    novel_A = [r for r in rows if r["tier"] == "A 高置信亮" and r["status"] == "novel"]
    print(f"\n=== TOP 20 高置信「亮」候选 (novel, p_bright>=0.75) ===")
    print(f"{'cod':>10} {'formula':34} {'p_bright':>9}")
    for r in sorted(novel_A, key=lambda r: r["p_bright"], reverse=True)[:20]:
        print(f"{r['cod']:>10} {str(r['formula'])[:34]:34} {r['p_bright']:>9}")


if __name__ == "__main__":
    main()
