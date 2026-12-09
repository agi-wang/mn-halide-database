#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Leakage check for the GNN emission/PLQY labels.

Risk: if two structures that are (near-)identical compounds sit in different
CV folds, the GNN can "memorize" rather than generalize, inflating R2.
We check, among the LABELED (emission / plqy) bromide graphs, how many share
(1) an identical formula string, or
(2) an identical composition (element-count tuple) + atom count.
Both are cheap proxies for duplicate / polymorph structures.
"""
import os, pickle, json, re, collections
import numpy as np

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')
HALIDE_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def family_of(g):
    s = {m.group(1) for m in HALIDE_RE.finditer(g.get("formula") or "")
         if m.group(1) in ("Br", "Cl", "I", "F")}
    return next(iter(s)) if len(s) == 1 else ("mixed" if s else "none")


def composition(g):
    """Element-count tuple from node_feat one-hot + is_Mn column."""
    vocab = g["vocab"]
    nf = g["node_feat"]
    cnt = {}
    for k, el in enumerate(vocab):
        c = float(nf[:, k].sum())
        if c > 0.5:
            cnt[el] = int(round(c))
    mn = float(nf[:, len(vocab)].sum())
    if mn > 0.5:
        cnt["Mn"] = int(round(mn))
    return tuple(sorted((e, n) for e, n in cnt.items()))


def main():
    with open(GRAPHS, "rb") as f:
        data = pickle.load(f)
    graphs = [dict(g, vocab=data["vocab"]) for g in data["graphs"]
              if g["n_atoms"] <= 500]

    for target in ("emission_nm", "plqy"):
        labeled = [g for g in graphs if g.get(target) is not None and family_of(g) == "Br"]
        # (1) formula-string duplicates
        by_formula = collections.defaultdict(list)
        for g in labeled:
            by_formula[g["formula"]].append(g["cod"])
        dup_f = {f: c for f, c in by_formula.items() if len(c) > 1}
        # (2) composition + n_atoms duplicates
        by_comp = collections.defaultdict(list)
        for g in labeled:
            by_comp[(composition(g), g["n_atoms"])].append(g["cod"])
        dup_c = {k: v for k, v in by_comp.items() if len(v) > 1}

        print(f"\n=== {target}: Br labeled n={len(labeled)} ===")
        print(f"  unique formulas: {len(by_formula)} (duplicated formulas: {len(dup_f)})")
        for f, c in dup_f.items():
            print(f"    formula '{f}': CODs {c}")
        print(f"  unique (composition,atoms): {len(by_comp)} "
              f"(duplicated groups: {len(dup_c)})")
        for (comp, nat), c in dup_c.items():
            print(f"    comp={comp} atoms={nat}: CODs {c}")
        # fraction of labeled that participate in a duplicate group
        in_dup = sum(len(c) for c in dup_f.values())
        print(f"  --> {in_dup}/{len(labeled)} labeled graphs share a formula with "
              f"another labeled graph (cross-fold leakage risk)")


if __name__ == "__main__":
    main()
