#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""integrate_cod_pool.py — filter the downloaded COD pool and grow the library.

Keeps a pool CIF iff its _chemical_formula_sum contains Mn AND at least one
halide (F/Cl/Br/I), and its COD id is not already in 01_structures/cifs.
Qualifying files are COPIED into 01_structures/cifs (raw pool stays untouched).

Outputs:
  00_raw/cod/pool_integration_report.json   summary + composition stats
  00_raw/cod/pool_composition.csv           one row per pool file

Usage:  python3 scripts/integrate_cod_pool.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import glob, json, os, re, shutil, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cif_to_graph as CG

WS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '')
POOL = os.path.join(WS, "00_raw/cod/pool_cifs")
CIFS = os.path.join(WS, "01_structures/cifs")
REPORT = os.path.join(WS, "00_raw/cod/pool_integration_report.json")
COMP = os.path.join(WS, "00_raw/cod/pool_composition.csv")
HALS = ("F", "Cl", "Br", "I")

TOK = re.compile(r"\b([A-Z][a-z]?)(\d*)")


def counts_of(formula):
    """'- C22 H20 As Br Fe3 Mn N O14 -' -> {'C':22, ..., 'Mn':1, ...}"""
    c = {}
    for el, n in TOK.findall(formula):
        if el in ("H",) :
            continue
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    return c


def formula_of(path):
    t = open(path, encoding="utf-8", errors="ignore").read()
    m = re.search(r"_chemical_formula_sum\s+'([^']*)'", t)
    if not m:
        m = re.search(r'_chemical_formula_sum\s+"([^"]*)"', t)
    return (m.group(1) if m else ""), t


def main():
    pool = sorted(glob.glob(os.path.join(POOL, "*.cif")))
    existing = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CIFS, "*.cif"))}
    print(f"pool files: {len(pool)} | library already has: {len(existing)}")

    rows, integrated, skipped = [], 0, {"no_formula": 0, "no_mn": 0, "no_halide": 0,
                                        "already_in_library": 0, "unparseable": 0}
    from collections import Counter
    combo = Counter()
    for k, p in enumerate(pool, 1):
        cid = os.path.basename(p)[:-4]
        f, t = formula_of(p)
        cnt = counts_of(f) if f else {}
        if not cnt:
            # fall back to atom sites (some deposits lack _chemical_formula_sum)
            try:
                cell, symops, sites = CG.parse_cif(t)
                els = {CG.element_of(s["label"], s.get("type")) for s in sites}
                els.discard("X")
                cnt = {e: 1 for e in els}
            except Exception:
                cnt = {}
        if not cnt:
            skipped["unparseable"] += 1
            reason = "unparseable"
        elif "Mn" not in cnt:
            skipped["no_mn"] += 1
            reason = "no_mn"
        else:
            hal = [h for h in HALS if h in cnt]
            if not hal:
                skipped["no_halide"] += 1
                reason = "no_halide"
            elif cid in existing:
                skipped["already_in_library"] += 1
                reason = "already_in_library"
            else:
                shutil.copy2(p, os.path.join(CIFS, cid + ".cif"))
                existing.add(cid)
                integrated += 1
                combo["/".join(sorted(hal))] += 1
                reason = "integrated"
        if k % 1000 == 0:
            print(f"  {k}/{len(pool)} integrated={integrated}", flush=True)
        rows.append(dict(cod=cid, formula=f,
                         mn=int(cnt.get("Mn", 0)),
                         Cl=int(cnt.get("Cl", 0)), Br=int(cnt.get("Br", 0)),
                         I=int(cnt.get("I", 0)), F=int(cnt.get("F", 0)),
                         reason=reason))

    import pandas as pd
    pd.DataFrame(rows).to_csv(COMP, index=False)
    rep = dict(pool_files=len(pool), integrated=integrated, skipped=skipped,
               new_by_halide_combo=dict(combo),
               library_total_after=len(existing),
               date="2026-10-14")
    json.dump(rep, open(REPORT, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
