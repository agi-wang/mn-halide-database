#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Join expanded_catalog.csv + cif_parameters.csv + characterization.csv +
verification.csv into a single master table (mnbr_master.csv)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import csv, json, os

BASE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_curated/mnbr-full-data'))
CAT = os.path.join(PKG, "expanded_catalog.csv")
CIF = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '01_structures/cif_parameters.csv'))
CHAR = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '02_extracted/characterization.csv')
VER = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/audits/verification.csv')
OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/mnbr_master.csv')


def load_keyed(path, key, rest=True):
    d = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d[r[key]] = r
    return d


def main():
    cat = list(csv.DictReader(open(CAT, encoding="utf-8")))
    cif = load_keyed(CIF, "cod_id")
    char = load_keyed(CHAR, "id")
    ver = load_keyed(VER, "id")

    cols = ["id", "system", "compound_name", "formula", "halide", "ligand_or_cation",
            "doi", "ccdc", "cod", "free_cif_url", "year",
            "plqy_percent", "em_nm",
            # CIF structural params
            "cif_formula_sum", "space_group", "sg_number",
            "a", "b", "c", "alpha", "beta", "gamma", "volume", "Z", "R1", "wR",
            "cif_journal", "cif_year", "cif_title",
            # characterization from abstract
            "plqy_abstract", "emission_nm_abstract", "lifetime_abstract", "methods_abstract",
            # verification
            "formula_match", "cod_consistent", "name_consistent", "conclusion", "notes"]
    out = []
    for r in cat:
        cod = r["cod"].strip()
        cp = cif.get(cod, {})
        ch = char.get(r["id"], {})
        v = ver.get(r["id"], {})
        out.append({
            "id": r["id"], "system": r["system"], "compound_name": r["compound_name"],
            "formula": r["formula"], "halide": r["halide"], "ligand_or_cation": r["ligand_or_cation"],
            "doi": r["doi"], "ccdc": r["ccdc"], "cod": cod, "free_cif_url": r["free_cif_url"],
            "year": r["year"], "plqy_percent": r["plqy_percent"], "em_nm": r["em_nm"],
            "cif_formula_sum": cp.get("formula_sum", ""), "space_group": cp.get("space_group", ""),
            "sg_number": cp.get("sg_number", ""), "a": cp.get("a", ""), "b": cp.get("b", ""),
            "c": cp.get("c", ""), "alpha": cp.get("alpha", ""), "beta": cp.get("beta", ""),
            "gamma": cp.get("gamma", ""), "volume": cp.get("volume", ""), "Z": cp.get("Z", ""),
            "R1": cp.get("R1", ""), "wR": cp.get("wR", ""), "cif_journal": cp.get("journal", ""),
            "cif_year": cp.get("year", ""), "cif_title": cp.get("title", ""),
            "plqy_abstract": ch.get("plqy_abstract", ""), "emission_nm_abstract": ch.get("emission_nm_abstract", ""),
            "lifetime_abstract": ch.get("lifetime_abstract", ""), "methods_abstract": ch.get("methods_abstract", ""),
            "formula_match": v.get("formula_match", ""), "cod_consistent": v.get("cod_consistent", ""),
            "name_consistent": v.get("name_consistent", ""), "conclusion": v.get("conclusion", ""),
            "notes": v.get("notes", ""),
        })
    with idem.atomic_text(OUT, encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(out)
    n = len(out)
    print("Wrote %s with %d rows, %d columns" % (OUT, n, len(cols)))
    # quick counts
    print("neutral/ionic:", sum(1 for r in out if r["system"] == "neutral"),
          "/", sum(1 for r in out if r["system"] == "ionic"))
    print("with CIF:", sum(1 for r in out if r["cod"]))
    print("with catalog PLQY:", sum(1 for r in out if r["plqy_percent"].strip()))


if __name__ == "__main__":
    main()
