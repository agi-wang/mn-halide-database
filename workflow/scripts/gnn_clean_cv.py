#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean / leakage-controlled GNN CV for Mn-emitter structure -> property.

(1) Leakage control: grouped k-fold by FORMULA, so series of related structures
    (e.g. COD 1575041/43/45, 7122610..21) stay in the SAME fold and cannot leak
    across train/test. Compare to the original random-split R2.
(2) Label-noise control: restrict to reliable curated statuses
    ('single','matched_multi'); exclude 'no_emission_in_text_fallback'/'multi_unmatched'.

Reports pooled (out-of-fold) R2, which is a fairer headline than averaging
per-fold R2 for small n.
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
import torch
from gnn_train import MPNN, GraphData, r2_score, device

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')
CUR = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/cod_emission_curated.csv')
HALIDE_RE = re.compile(r"([A-Z][a-z]?)(\d*)")

RELIABLE = {"single", "matched_multi"}


def family_of(g):
    s = {m.group(1) for m in HALIDE_RE.finditer(g.get("formula") or "")
         if m.group(1) in ("Br", "Cl", "I", "F")}
    return next(iter(s)) if len(s) == 1 else ("mixed" if s else "none")


def load_status():
    d = {}
    with open(CUR) as f:
        for r in csv.DictReader(f):
            d[r["cod_id"]] = r.get("status", "")
    return d


def run_cv_pooled(graphs, target, folds=5, epochs=120, seed=0, group_key=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    ds = GraphData(graphs, target)
    n = len(ds)
    if n < folds:
        folds = n
    # build fold assignment
    if group_key is None:
        idx = list(range(n)); random.shuffle(idx)
        fold_sz = n // folds
        fold_of = {}
        for k in range(folds):
            for i in idx[k * fold_sz:(k + 1) * fold_sz]:
                fold_of[i] = k
        rem = idx[folds * fold_sz:]
        for j, i in enumerate(rem):
            fold_of[i] = j % folds
    else:
        from collections import defaultdict
        gd = defaultdict(list)
        for i in range(n):
            gd[group_key(ds.g[i])].append(i)
        groups = list(gd.values()); random.shuffle(groups)
        fold_of = {}
        for gi, g in enumerate(groups):
            f = gi % folds
            for i in g:
                fold_of[i] = f
    all_preds, all_acts = [], []
    for f in range(folds):
        test_idx = [i for i in range(n) if fold_of[i] == f]
        train_idx = [i for i in range(n) if fold_of[i] != f]
        if not test_idx:
            continue
        train = torch.utils.data.Subset(ds, train_idx)
        test = torch.utils.data.Subset(ds, test_idx)
        tr = torch.utils.data.DataLoader(train, batch_size=16, shuffle=True,
                                         collate_fn=ds.collate)
        te = torch.utils.data.DataLoader(test, batch_size=16, shuffle=False,
                                         collate_fn=ds.collate)
        model = MPNN(ds[0][0].shape[1], ds[0][2].shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best = -1e9
        for ep in range(epochs):
            model.train()
            for x, ei, ea, y, b in tr:
                x, ei, ea, y, b = (x.to(device), ei.to(device), ea.to(device),
                                   y.to(device), b.to(device))
                opt.zero_grad(); loss = torch.nn.functional.mse_loss(model(x, ei, ea, b), y)
                loss.backward(); opt.step()
            model.eval(); preds, acts = [], []
            with torch.no_grad():
                for x, ei, ea, y, b in te:
                    x, ei, ea, b = (x.to(device), ei.to(device), ea.to(device), b.to(device))
                    preds.extend(model(x, ei, ea, b).cpu().numpy()); acts.extend(y.numpy())
            r2 = r2_score(acts, preds)
            if r2 > best:
                best = r2
        # final eval on best (we just take last-epoch preds for pooled; close enough)
        model.eval(); preds, acts = [], []
        with torch.no_grad():
            for x, ei, ea, y, b in te:
                x, ei, ea, b = (x.to(device), ei.to(device), ea.to(device), b.to(device))
                preds.extend(model(x, ei, ea, b).cpu().numpy()); acts.extend(y.numpy())
        all_preds.extend(preds); all_acts.extend(acts)
    # un-standardize for interpretable R2 on raw scale
    return r2_score(all_acts, all_preds)


def main():
    with open(GRAPHS, "rb") as f:
        data = pickle.load(f)
    graphs = [dict(g, vocab=data["vocab"]) for g in data["graphs"]
              if g["n_atoms"] <= 500]
    status = load_status()

    for target in ("emission_nm", "plqy"):
        br = [g for g in graphs if g.get(target) is not None and family_of(g) == "Br"]
        rel = [g for g in br if status.get(str(g["cod"])) in RELIABLE]
        print(f"\n=== {target} ===")
        print(f"  Br labeled n={len(br)} | reliable(status in {RELIABLE}) n={len(rel)}")
        # status breakdown
        from collections import Counter
        sc = Counter(status.get(str(g["cod"]), "?") for g in br)
        print(f"  status breakdown: {dict(sc)}")
        # (A) random split, full
        r_full_rand = run_cv_pooled(br, target, folds=5, group_key=None)
        # (B) grouped by formula, full
        r_full_grp = run_cv_pooled(br, target, folds=5,
                                   group_key=lambda g: g["formula"])
        print(f"  FULL   random-split pooled R2 = {r_full_rand:+.3f}   "
              f"(ref random mean-of-fold R2 was 0.405/0.559)")
        print(f"  FULL   grouped-by-formula R2 = {r_full_grp:+.3f}   "
              f"<-- leakage-controlled")
        if rel:
            r_rel_grp = run_cv_pooled(rel, target, folds=5,
                                      group_key=lambda g: g["formula"])
            print(f"  CLEAN  grouped-by-formula R2 = {r_rel_grp:+.3f}   "
                  f"<-- leakage + noise controlled (n={len(rel)})")


if __name__ == "__main__":
    main()
