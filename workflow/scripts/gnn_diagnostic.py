#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diagnostic: is the GNN emission/PLQY R2 just halide-family memorization?

Compares the GNN CV R2 against a trivial "halide-family mean" baseline,
computed under the EXACT same 5-fold partition the GNN used (seed=0,
shuffled index, fold_sz = n//5). This isolates whether the GNN learned
genuine fine structure or merely "which halide is this" (Br~520, Cl~400, I~600).
"""
# [idem] 统一随机种子
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
try:
    import idem
    idem.seed_everything()
except Exception:
    pass
import os, pickle, re, random
import numpy as np

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')

HALIDE_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def parse_halides(token):
    """Return set of halide element symbols present in a formula token/string."""
    out = set()
    for m in HALIDE_RE.finditer(token or ""):
        el = m.group(1)
        if el in ("Br", "Cl", "I", "F"):
            out.add(el)
    return out


def family_of(g):
    """Halide family of a graph: 'Br'/'Cl'/'I'/'F'/'mixed'/'none'."""
    s = set()
    if g.get("formula"):
        s |= parse_halides(g["formula"])
    # fallback: scan node_feat one-hot via vocab if formula empty
    if not s and "vocab" in g and "node_feat" in g:
        v = g["vocab"]
        for h in ("Br", "Cl", "I", "F"):
            if h in v and g["node_feat"][:, v.index(h)].sum() > 0:
                s.add(h)
    if len(s) == 0:
        return "none"
    if len(s) == 1:
        return next(iter(s))
    return "mixed"


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot


def family_baseline_cv(graphs, target, vocab, folds=5, seed=0):
    """Leave-fold-out within-family mean prediction, same split as GNN run_cv."""
    random.seed(seed); np.random.seed(seed)
    gs = [g for g in graphs if g.get(target) is not None]
    n = len(gs)
    idx = list(range(n))
    random.shuffle(idx)
    fold_sz = n // folds
    r2s = []
    fams_test = []
    for k in range(folds):
        test_idx = idx[k * fold_sz:(k + 1) * fold_sz]
        train_idx = [i for i in idx if i not in test_idx]
        fam_sum, fam_cnt = {}, {}
        for i in train_idx:
            fam = family_of(gs[i])
            fam_sum[fam] = fam_sum.get(fam, 0) + gs[i][target]
            fam_cnt[fam] = fam_cnt.get(fam, 0) + 1
        fam_mean = {f: fam_sum[f] / fam_cnt[f] for f in fam_sum}
        gmean = float(np.mean([gs[i][target] for i in train_idx]))
        preds, acts = [], []
        for i in test_idx:
            fam = family_of(gs[i])
            fams_test.append(fam)
            preds.append(fam_mean.get(fam, gmean))
            acts.append(gs[i][target])
        r2s.append(r2_score(acts, preds))
    return np.array(r2s), fams_test


def main():
    with open(GRAPHS, "rb") as f:
        data = pickle.load(f)
    MAX_ATOMS = 500
    graphs = [dict(g, vocab=data["vocab"]) for g in data["graphs"]
              if g["n_atoms"] <= MAX_ATOMS]
    print(f"loaded {len(data['graphs'])} graphs -> kept {len(graphs)} (n_atoms<={MAX_ATOMS})")

    # family distribution among labeled
    for target in ("emission_nm", "plqy"):
        labeled = [g for g in graphs if g.get(target) is not None]
        fc = {}
        for g in labeled:
            fc[family_of(g)] = fc.get(family_of(g), 0) + 1
        print(f"\n[{target}] n={len(labeled)}  family dist = {fc}")

    # per-family emission/plqy stats (global, for interpretation)
    for target, unit in (("emission_nm", "nm"), ("plqy", "%")):
        print(f"\n=== per-family {target} ({unit}) ===")
        by_fam = {}
        for g in graphs:
            if g.get(target) is None:
                continue
            by_fam.setdefault(family_of(g), []).append(g[target])
        for fam in sorted(by_fam):
            arr = np.array(by_fam[fam])
            print(f"  {fam:7s} n={len(arr):3d}  mean={arr.mean():.1f}  std={arr.std():.1f}  "
                  f"min={arr.min():.1f}  max={arr.max():.1f}")

    # family-mean baseline CV, compared against GNN
    print("\n=== family-mean baseline CV (same folds as GNN) vs GNN ===")
    print("baseline XGBoost :  emission CV R2 = -0.13 | plqy CV R2 = +0.54")
    print("GNN (prior run)  :  emission CV R2 =  0.405 +/- 0.246 | plqy CV R2 = 0.559 +/- 0.285")
    for target, gnn_mean, gnn_std in (
            ("emission_nm", 0.405, 0.246), ("plqy", 0.559, 0.285)):
        arr, _ = family_baseline_cv(graphs, target, data["vocab"])
        print(f"  family-baseline [{target}] CV R2 = {arr.mean():.3f} +/- {arr.std():.3f}  "
              f"(folds={list(np.round(arr,2))})   <-- GNN was {gnn_mean:.3f}")


if __name__ == "__main__":
    main()
