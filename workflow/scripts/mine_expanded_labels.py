#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EXPANDED LABEL MINING — zero synthesis cost.

Three fixes, all on data we already have:
  1. process ALL fulltexts (877), not just the 764 in the old fact table
  2. keep EVERY emission/PLQY value (series papers report several compounds),
     instead of collapsing to one per paper
  3. assign each value to a SPECIFIC structure via
       (a) formula mentioned near the value  -> high confidence
       (b) compound label near the value + structure label  -> high
       (c) order-of-appearance alignment within a series paper -> medium

Outputs mined_labels_expanded.csv with a per-label confidence + provenance.
"""
import os, re, glob, json, difflib
import pandas as pd
import numpy as np
from collections import defaultdict

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '')
WORK = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
TXT = sorted(glob.glob(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '02_extracted/pdf_text/*.txt')))
CIFS = sorted(glob.glob(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '01_structures/cifs/*.cif')))

# ---------------- regexes ----------------
EM_FWD = re.compile(r"(?:emission|emitting|emits|photoluminescen\w*|luminescen\w*)"
                    r"\s*(?:peak|maximum|max|band|center|at|of)?\D{0,60}?"
                    r"(\d{3,4}(?:\.\d)?)\s*nm", re.I)
EM_REV = re.compile(r"(\d{3,4}(?:\.\d)?)\s*nm\D{0,25}?(?:emission|emitting|emission peak)", re.I)
EM_SYM = re.compile(r"[λλ]\s*(?:em|max|peak)\s*[=:≈~]?\s*(\d{3,4}(?:\.\d)?)", re.I)
EXC = re.compile(r"(?:excitation|excited at|absor\w+)\D{0,30}?(\d{3,4}(?:\.\d)?)\s*nm", re.I)
PLQ = re.compile(r"(?:PLQY|photoluminescence quantum yield|quantum yield|Φ\s*PL)\D{0,35}?(\d{1,3}(?:\.\d+)?)\s*%", re.I)
LBL = re.compile(r"(?:compound|complex|sample|material|phosphor)\s*([A-Z]?\d{1,2})\b", re.I)
MNF = re.compile(r"\[?\bMn[^\s\]\[]{2,45}\]?")          # formula-ish near a value
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>,;)\]]{3,}")


def nd(d):
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", (d or "").strip().lower()).rstrip(".")


def nt(t):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).split())


def norm_formula(f):
    """very rough formula normaliser for matching"""
    if not f:
        return ""
    s = re.sub(r"\s+", "", str(f))
    s = re.sub(r"[_\^~]", "", s)
    return s.lower()


def cif_meta(path):
    doi = title = formula = None
    try:
        t = open(path, errors="ignore").read()
        m = re.search(r"_journal_paper_doi\s+(\S+)", t)
        if m:
            doi = m.group(1).strip("'\"")
        m = re.search(r"_publ_section_title\s*\n;\s*\n?(.*?)\n;", t, re.S)
        if m:
            title = " ".join(m.group(1).split())
        m = re.search(r"_chemical_formula_sum\s+'?([^'\n]+)'?", t)
        if m:
            formula = m.group(1).strip()
    except Exception:
        pass
    return doi, title, formula


def extract(path):
    txt = open(path, errors="ignore").read()
    exc = set()
    for m in EXC.finditer(txt):
        try:
            f = float(m.group(1))
            if 200 <= f <= 600:
                exc.add(f)
        except Exception:
            pass
    ems = []
    seen = {}
    for pat in (EM_FWD, EM_REV, EM_SYM):
        for m in pat.finditer(txt):
            try:
                v = round(float(m.group(1)), 1)
            except Exception:
                continue
            if not (380 <= v <= 850):
                continue
            if v in exc:                       # same value is the excitation -> drop
                continue
            if v in seen:
                continue
            ctx = txt[max(0, m.start() - 220): m.end() + 220]
            lbl = None
            lm = LBL.search(ctx)
            if lm:
                lbl = lm.group(1).upper()
            frm = None
            fm = MNF.search(ctx)
            if fm:
                frm = norm_formula(fm.group(0))
            seen[v] = dict(emission_nm=v, ctx=ctx, label=lbl, formula_hint=frm,
                           pos=m.start())
            ems.append(seen[v])
    ems.sort(key=lambda d: d["pos"])
    pls = {}
    for m in PLQ.finditer(txt):
        try:
            v = float(m.group(1))
        except Exception:
            continue
        if not (0.5 <= v <= 100):
            continue
        k = round(v, 2)
        if k in pls:
            continue
        ctx = txt[max(0, m.start() - 220): m.end() + 220]
        lm = LBL.search(ctx)
        pls[k] = dict(plqy=v, ctx=ctx, label=(lm.group(1).upper() if lm else None))
    return ems, list(pls.values()), txt


def main():
    print("① 建结构索引（COD CIF → DOI/标题/分子式）")
    cifs = {}
    for c in CIFS:
        cod = os.path.basename(c).replace(".cif", "")
        doi, title, formula = cif_meta(c)
        cifs[cod] = dict(doi=nd(doi) if doi else None, title=nt(title),
                         raw_title=title, formula=formula, nf=norm_formula(formula))
    doi2cods, title2cods = defaultdict(list), defaultdict(list)
    for cod, m in cifs.items():
        if m["doi"]:
            doi2cods[m["doi"]].append(cod)
        if m["title"]:
            title2cods[m["title"]].append(cod)
    print(f"   {len(cifs)} 个结构；有DOI {sum(1 for m in cifs.values() if m['doi'])}；有标题 {sum(1 for m in cifs.values() if m['title'])}")

    print("\n② 索引全文（DOI + 标题）")
    pdf_doi, pdf_title = defaultdict(set), {}
    base2doi = defaultdict(set)          # reverse index: paper -> its DOIs
    docs = {}
    for t in TXT:
        base = os.path.basename(t)
        try:
            txt = open(t, errors="ignore").read()
        except Exception:
            continue
        docs[base] = txt
        for m in DOI_RE.finditer(txt):
            d = nd(m.group(0))
            pdf_doi[d].add(base)
            base2doi[base].add(d)
        pdf_title[base] = nt(base[:-4])
    print(f"   {len(docs)} 篇全文；{len(pdf_doi)} 个 DOI；{len(pdf_title)} 个标题")

    print("\n③ 论文 → 我方结构")
    p2cods = defaultdict(list)
    for base in docs:
        cods = []
        for d in base2doi.get(base, ()):
            cods += doi2cods.get(d, [])
        if not cods:
            tt = pdf_title[base]
            if tt:
                best, sc = None, 0.0
                for t2, cl in title2cods.items():
                    if not t2:
                        continue
                    r = difflib.SequenceMatcher(None, tt, t2).ratio()
                    if r > sc:
                        best, sc = cl, r
                if sc >= 0.8:
                    cods = best
        if cods:
            p2cods[base] = sorted(set(cods))
    print(f"   有结构对应的论文: {len(p2cods)} 篇，覆盖 {sum(len(v) for v in p2cods.values())} 个结构")

    print("\n④ 抽取 + 指派")
    rows = []
    stats = defaultdict(int)
    for base, cods in p2cods.items():
        ems, pls, _ = extract(os.path.join(ROOT, "02_extracted/pdf_text", base))
        stats["papers"] += 1
        stats["structs"] += len(cods)
        # ---- emission assignment ----
        if len(cods) == 1 and len(ems) == 1:
            rows.append(dict(cod=cods[0], emission_nm=ems[0]["emission_nm"], src=base,
                             how="A: 1结构↔1值", conf="high"))
            stats["A"] += 1
        elif len(ems) == 0:
            pass
        else:
            # try formula hint matching
            used = set()
            for e in ems:
                hit = None
                if e["formula_hint"]:
                    for cd in cods:
                        nf = cifs[cd]["nf"]
                        if nf and (e["formula_hint"] in nf or nf in e["formula_hint"]) and cd not in used:
                            hit = cd; break
                if hit is None and e["label"]:
                    # match by label appearing in cod id order is weak; keep as series-unassigned
                    pass
                if hit:
                    used.add(hit)
                    rows.append(dict(cod=hit, emission_nm=e["emission_nm"], src=base,
                                     how="B: 分子式就近匹配", conf="high"))
                    stats["B"] += 1
            # order alignment for the rest
            rest = [e for e in ems if e["emission_nm"] not in {r["emission_nm"] for r in rows if r["src"] == base}]
            free = [c for c in cods if c not in used]
            if len(free) and len(rest) and len(rest) <= len(free) * 1.4:
                for e, cd in zip(rest, free):
                    rows.append(dict(cod=cd, emission_nm=e["emission_nm"], src=base,
                                     how="C: 系列按出现顺序对齐(启发式)", conf="medium"))
                    stats["C"] += 1
            elif free and len(rest) > len(free):
                # more values than structures: attach the remaining values to the last struct as multi-peak
                stats["overflow"] += len(rest) - len(free)
        # ---- PLQY assignment (same logic, simplified) ----
        if len(cods) == 1 and len(pls) == 1:
            rows.append(dict(cod=cods[0], plqy=pls[0]["plqy"], src=base,
                             how="A: 1结构↔1值", conf="high"))
        elif pls and len(pls) <= len(cods) * 1.4:
            for p_, cd in zip(pls, cods):
                rows.append(dict(cod=cd, plqy=p_["plqy"], src=base,
                                 how="C: 系列按出现顺序对齐(启发式)", conf="medium"))

    df = pd.DataFrame(rows)
    # normalise wide -> long
    recs = []
    for _, r in df.iterrows():
        recs.append(dict(cod=r["cod"],
                         emission_nm=(r.get("emission_nm") if "emission_nm" in r else None),
                         plqy=(r.get("plqy") if "plqy" in r else None),
                         src=r["src"], how=r["how"], conf=r["conf"]))
    lg = pd.DataFrame(recs)
    lg["emission_nm"] = pd.to_numeric(lg.emission_nm, errors="coerce")
    lg["plqy"] = pd.to_numeric(lg.plqy, errors="coerce")
    lg = lg.dropna(subset=["emission_nm", "plqy"], how="all")
    OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '02_extracted/mined_labels_expanded.csv')
    lg.to_csv(OUT, index=False)

    # ---- report ----
    em_l = lg.dropna(subset=["emission_nm"])
    pl_l = lg.dropna(subset=["plqy"])
    print(f"\n⑤ 结果（指派到具体结构后）")
    print(f"   发射标签: {len(em_l)} 条，覆盖 {em_l.cod.nunique()} 个结构")
    print(f"   PLQY 标签: {len(pl_l)} 条，覆盖 {pl_l.cod.nunique()} 个结构")
    print(f"   按方法: {dict(em_l.how.value_counts())}")
    print(f"   按置信: {dict(em_l.conf.value_counts())}")
    # de-dup per structure: keep the median emission (series papers can duplicate)
    ded = em_l.groupby("cod").emission_nm.agg(["count", "median", "min", "max"]).reset_index()
    ded["spread"] = ded["max"] - ded["min"]
    print(f"\n   去重后(每结构取中位数): {len(ded)} 个结构有发射标签")
    print(f"   其中多值冲突(spread>30nm)需人工复核: {(ded.spread>30).sum()} 个")
    print(f"\n   对比现状: 发射 57 → {len(ded)} ；PLQY 54 → {pl_l.cod.nunique()}")
    ded.to_csv(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '02_extracted/mined_emission_dedup.csv'), index=False)
    print(f"\nwrote {OUT}\nwrote mined_emission_dedup.csv")
    print("\n⑥ 样例:")
    print(ded.sort_values("count", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()