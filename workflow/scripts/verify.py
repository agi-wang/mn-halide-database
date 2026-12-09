#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify each catalog entry's identity: compare CIF _chemical_formula_sum vs
catalog formula (normalized element counts), COD id consistency, Mn/Br stoichiometry
vs neutral/ionic system, and compound-name consistency. Output verification_report.md
and verification.csv (one row per catalog entry)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import csv, json, os, re

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
PKG = os.path.join(os.path.join(ROOT, '03_curated/mnbr-full-data'))
CAT = os.path.join(PKG, "expanded_catalog.csv")
META = os.path.join(ROOT, '01_structures/cif_meta.json')
OUT_MD = os.path.join(ROOT, '04_models/audits/verification_report.md')
OUT_CSV = os.path.join(ROOT, '04_models/audits/verification.csv')


def normalize_formula(s):
    if not s:
        return {}
    toks = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", s)
    d = {}
    for el, n in toks:
        if not el:
            continue
        try:
            v = float(n) if n else 1.0
        except ValueError:
            v = 1.0
        d[el] = d.get(el, 0.0) + v
    return d


def main():
    def fi(x):
        return ("%g" % x) if isinstance(x, (int, float)) else "—"
    meta = json.load(open(META, encoding="utf-8"))
    rows = list(csv.DictReader(open(CAT, encoding="utf-8")))
    out = []
    report = ["# Verification Report — 化合物身份核验", ""]
    report.append("逐条目确认 CIF 是否对应目录所声称的化合物（是不是这个）。")
    report.append("")
    report.append("| id | system | COD | 目录分子式 | CIF分子式 | Mn | Br(目录/结构) | 公式一致 | COD一致 | 名一致 | 结论 |")
    report.append("|----|--------|-----|-----------|----------|----|------|------|------|------|------|")
    npass = nflag = 0
    for r in rows:
        cid = r["id"]; cod = r["cod"].strip(); sys = r["system"].strip()
        cat_formula = r["formula"].strip()
        has_cif = bool(cod) and cod in meta
        issues = []
        if not has_cif:
            concl = "NO_CIF"
            issues.append("无 COD CIF（付费/CCDC/非 COD），结构身份无法从 CIF 核验，依 DOI/CCDC 断言")
            cn = cm = None; br_cat = br_cif = "—"; fmatch = "N/A"; cod_ok = "N/A"; nm_ok = "N/A"
        else:
            m = meta[cod]
            cf = normalize_formula(re.split(r"[\s(]", cat_formula)[0])
            cif = normalize_formula(m["formula_sum"])
            cn = cf.get("Mn", 0); cm = cif.get("Mn", 0)
            br_cat = int(cf.get("Br", 0)); br_cif = int(cif.get("Br", 0))
            # formula match (element sets + counts)
            if cat_formula and m["formula_sum"]:
                fmatch = "YES" if cf == cif else "NO"
                if cf != cif:
                    issues.append("分子式不一致: 目录%s vs CIF %s" % (cat_formula, m["formula_sum"]))
            else:
                fmatch = "N/A"
            cod_ok = "YES" if m["cod_header"] == cod else "NO"
            if m["cod_header"] != cod:
                issues.append("COD 编号不一致: 文件名 %s vs 头 %s" % (cod, m["cod_header"]))
            # Mn presence
            if cm == 0:
                issues.append("CIF 中未检出 Mn")
            # Br stoichiometry sanity (relaxed): neutral(Br halide) expects 2*Mn;
            # ionic expects >=4*Mn (cation may carry extra Br, e.g. brominated pyridinium)
            br_ok = True
            if sys == "neutral":
                if r["halide"].strip() == "Br" and cm:
                    br_ok = (br_cif == 2 * int(cm))
            else:  # ionic
                if cm:
                    br_ok = (br_cif >= 4 * int(cm))
            if not br_ok:
                issues.append("Br 数=%d 与 %s 体系(Mn=%g)不符" % (br_cif, sys, cm))
            # name consistency (loose: catalog compound contains CIF name token or vice versa)
            nm_ok = "N/A"
            if m["name"]:
                nm = m["name"].lower()
                comp = r["compound_name"].lower()
                toks = re.findall(r"[a-z]{3,}|MnBr\d?", comp)
                shared = [t for t in toks if t in nm] or (["mnbr"] if "mnbr" in nm and "mnbr" in comp else [])
                nm_ok = "YES" if shared else "PARTIAL"
            concl = "PASS" if (fmatch == "YES" and cm > 0 and br_ok and cod_ok == "YES") else "FLAG"
        if concl == "PASS":
            npass += 1
        elif concl == "FLAG":
            nflag += 1
        report.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            cid, sys, cod or "—", cat_formula or "—", (meta[cod]["formula_sum"] if has_cif else "—"),
            fi(cm), fi(br_cat) + "/" + fi(br_cif),
            fmatch, cod_ok, nm_ok, concl))
        out.append({
            "id": cid, "system": sys, "cod": cod, "catalog_formula": cat_formula,
            "cif_formula": meta[cod]["formula_sum"] if has_cif else "",
            "formula_match": fmatch, "cod_consistent": cod_ok,
            "name_consistent": nm_ok, "conclusion": concl,
            "notes": "; ".join(issues),
        })
    with idem.atomic_text(OUT_CSV, encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader(); w.writerows(out)
    report.append("")
    report.append("## 汇总")
    report.append("- 总条目: %d" % len(rows))
    report.append("- PASS（CIF 结构身份确认）: %d" % npass)
    report.append("- FLAG（需人工复核）: %d" % nflag)
    report.append("- NO_CIF（无 COD 结构，仅 DOI/CCDC 断言）: %d" % sum(1 for o in out if o["conclusion"] == "NO_CIF"))
    report.append("")
    report.append("## FLAG / NO_CIF 明细")
    for o in out:
        if o["conclusion"] in ("FLAG", "NO_CIF"):
            report.append("- **%s** [%s] %s — %s" % (o["id"], o["system"], o["conclusion"], o["notes"] or "（无 CIF）"))
    with idem.atomic_text(OUT_MD, encoding="utf-8") as f:
        f.write("\n".join(report))
    print("PASS=%d FLAG=%d NO_CIF=%d" % (npass, nflag, sum(1 for o in out if o["conclusion"] == "NO_CIF")))
    print("Wrote %s and %s" % (OUT_MD, OUT_CSV))


if __name__ == "__main__":
    main()
