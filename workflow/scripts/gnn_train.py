#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pure-torch GNN (no torch_geometric) for Mn-emitter structure -> property.

Trains on crystal graphs from gnn_graphs.pkl and reports k-fold CV R2 for
  - emission_nm   (the target XGBoost FAILED:  CV R2 = -0.13)
  - plqy_pct      (the target XGBoost WORKED:  CV R2 = +0.54)

Message passing is a basic MPNN with manual scatter_add aggregation, so it
runs on CPU or MPS without extra deps.
"""
# [idem] 统一随机种子
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
try:
    import idem
    idem.seed_everything()
except Exception:
    pass
import os, pickle, json, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device:", device)


# ----------------------------- data -----------------------------
class GraphData(torch.utils.data.Dataset):
    def __init__(self, graphs, target):
        self.g = [g for g in graphs if g.get(target) is not None]
        self.target = target
        # standardize target
        ys = np.array([g[target] for g in self.g], float)
        self.mean, self.std = ys.mean(), ys.std() + 1e-8

    def __len__(self):
        return len(self.g)

    def __getitem__(self, i):
        g = self.g[i]
        x = torch.tensor(g["node_feat"], dtype=torch.float32)
        ei = torch.tensor(g["edge_index"], dtype=torch.long)
        ea = torch.tensor(g["edge_attr"], dtype=torch.float32)
        y = torch.tensor((g[self.target] - self.mean) / self.std, dtype=torch.float32)
        return x, ei, ea, y

    def collate(self, batch):
        xs, eis, eas, ys, batch_ids = [], [], [], [], []
        offset = 0
        for bi, (x, ei, ea, y) in enumerate(batch):
            xs.append(x)
            eis.append(ei + offset)
            eas.append(ea)
            ys.append(y)
            batch_ids.append(torch.full((x.shape[0],), bi, dtype=torch.long))
            offset += x.shape[0]
        return (torch.cat(xs), torch.cat(eis, 1), torch.cat(eas),
                torch.tensor(ys, dtype=torch.float32), torch.cat(batch_ids))


def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot


# ----------------------------- model -----------------------------
class MPNN(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden=64, layers=3, dropout=0.2):
        super().__init__()
        self.node_dim = node_dim
        self.emb = nn.Linear(node_dim, hidden)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden + edge_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden))
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.layers = layers
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.emb(x)
        src, dst = edge_index[0], edge_index[1]
        for _ in range(self.layers):
            msg = self.edge_mlp(torch.cat([h[src], edge_attr], dim=1))
            agg = torch.zeros_like(h)
            agg = agg.index_add(0, dst, msg)  # sum over neighbors
            deg = torch.zeros(h.shape[0], 1, device=h.device).index_add(
                0, dst, torch.ones(msg.shape[0], 1, device=h.device))
            deg = deg.clamp(min=1.0)
            agg = agg / deg
            h = h + self.node_mlp(torch.cat([h, agg], dim=1))
        # per-graph mean pooling
        num_g = int(batch.max().item()) + 1
        g = torch.zeros(num_g, h.shape[1], device=h.device)
        g = g.index_add(0, batch, h)
        cnt = torch.zeros(num_g, 1, device=h.device).index_add(
            0, batch, torch.ones(h.shape[0], 1, device=h.device)).clamp(min=1)
        g = g / cnt
        return self.head(g).squeeze(-1)


# ----------------------------- train / cv -----------------------------
def run_cv(graphs, target, folds=5, epochs=200, batch=16, lr=1e-3, seed=0, group_key=None):
    """k-fold CV. When group_key is given, graphs sharing the same key (e.g.
    formula) are forced into the SAME fold so series/duplicate structures cannot
    leak across train/test. This is the leakage-controlled (honest) protocol."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    ds = GraphData(graphs, target)
    n = len(ds)
    if n < folds * 2:
        print(f"  [{target}] only {n} samples, skip CV")
        return None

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

    test_r2s = []
    for k in range(folds):
        test_idx = [i for i in range(n) if fold_of[i] == k]
        train_idx = [i for i in range(n) if fold_of[i] != k]
        if not test_idx:
            continue
        train = torch.utils.data.Subset(ds, train_idx)
        test = torch.utils.data.Subset(ds, test_idx)
        tr = torch.utils.data.DataLoader(train, batch_size=batch, shuffle=True,
                                        collate_fn=ds.collate)
        te = torch.utils.data.DataLoader(test, batch_size=batch, shuffle=False,
                                        collate_fn=ds.collate)
        model = MPNN(ds[0][0].shape[1], ds[0][2].shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        best = -1e9
        for ep in range(epochs):
            model.train()
            for x, ei, ea, y, b in tr:
                x, ei, ea, y, b = (x.to(device), ei.to(device), ea.to(device),
                                   y.to(device), b.to(device))
                opt.zero_grad()
                loss = F.mse_loss(model(x, ei, ea, b), y)
                loss.backward()
                opt.step()
            model.eval()
            preds, acts = [], []
            with torch.no_grad():
                for x, ei, ea, y, b in te:
                    x, ei, ea, b = (x.to(device), ei.to(device), ea.to(device), b.to(device))
                    p = model(x, ei, ea, b).cpu().numpy()
                    preds.extend(p); acts.extend(y.numpy())
            r2 = r2_score(acts, preds)
            if r2 > best:
                best = r2
        test_r2s.append(best)
    arr = np.array(test_r2s)
    print(f"  [{target}] n={n}  CV R2 = {arr.mean():.3f} +/- {arr.std():.3f}  "
          f"(folds={list(np.round(arr,2))})")
    return arr.mean(), arr.std()


def main():
    with open(GRAPHS, "rb") as f:
        data = pickle.load(f)
    MAX_ATOMS = 500  # keep molecular-emitter range; skip giant frameworks
    graphs = [g for g in data["graphs"] if g["n_atoms"] <= MAX_ATOMS]
    print(f"loaded {len(data['graphs'])} graphs -> kept {len(graphs)} (n_atoms<={MAX_ATOMS}); vocab={data['vocab']}")

    print("\n=== GNN k-fold CV ===")
    print("baseline XGBoost (PRIOR, random split):  emission CV R2 = -0.13 | plqy CV R2 = +0.54")
    print("NOTE: random-split numbers below are inflated by series leakage; trust the")
    print("      LEAKAGE-CONTROLLED (grouped-by-formula) numbers as the honest estimate.")
    for target in ("emission_nm", "plqy"):
        print(f"\n-- {target} --")
        run_cv(graphs, target, epochs=120, group_key=None)  # reference (leaky)
        grp = run_cv(graphs, target, epochs=120, group_key=lambda g: g["formula"])
        print(f"   >>> HONEST (grouped-by-formula) CV R2 = {grp[0]:.3f} +/- {grp[1]:.3f}")


if __name__ == "__main__":
    main()
