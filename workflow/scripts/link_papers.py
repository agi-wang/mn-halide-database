#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""link_papers.py — paper -> compound linkage with informativeness control.

Lesson from probe 3: bare tokens like "MnBr2" (a *precursor*) produce a
degenerate Mn+halide signature that spuriously "uniquely" matches one CIF.
A signature is only usable as a compound identity when it carries the
organic part (>=3 distinct elements incl. C/N/P/S/O).

Tiers
  A  exactly one informative signature in the paper matches CIF(s)  -> compound known
  B  several informative signatures                              -> need per-value context
  C  only degenerate signatures                                  -> no compound link
"""
import os, re, glob, json, difflib
from collections import defaultdict, Counter
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = ROOT
WORK = os.path.join(WS, "scripts")
TXT = sorted(glob.glob(os.path.join(WS, "02_extracted/pdf_text") + "/*.txt"))
CIFS = sorted(glob.glob(os.path.join(WS, "01_structures/cifs") + "/*.cif"))
HAL = ("Cl", "Br", "I", "F")
ORG = ("C", "N", "P", "S", "O")
ELEMS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni
Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La
Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Th U""".split())
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>,;)\]]{3,}")
TOK = re.compile(r"[A-Za-z0-9()\[\]·.\-']*Mn[A-Za-z0-9()\[\]·.\-']*")
STOP = re.compile(r"^(Mn\d?|MnI{1,3}V?|MnX|Mnx|MnDoped|MnII|MnIII|MnIV)$", re.I)


def parse_counts(s):
    if not s:
        return None
    s = re.sub(r"[_\^~·•.]", "", str(s))
    out = Counter()

    def add(tok, mult):
        for m in re.finditer(r"([A-Z][a-z]?)(\d*)", tok):
            el, n = m.group(1), m.group(2)
            if el in ELEMS:
                out[el] += mult * (int(n) if n else 1)

    def expand(tok, mult):
        while "(" in tok or "[" in tok:
            m = re.search(r"[(\[]([^()\[\]]*)[)\]](\d*)", tok)
            if not m:
                break
            add(m.group(1), mult * (int(m.group(2)) if m.group(2) else 1))
            tok = tok[:m.start()] + tok[m.end():]
        add(tok, mult)

    expand(re.sub(r"[^\w()\[\]]", "", s), 1)
    return dict(out) if out else None


def sig(counts):
    if not counts:
        return ""
    return ",".join(f"{k}{counts[k]}" for k in sorted(counts) if counts.get(k))


def informative(counts):
    """true compound identity: has the organic part, not a bare MnX2 precursor"""
    if not counts or "Mn" not in counts:
        return False
    if not any(h in counts for h in HAL):
        return False
    distinct = [e for e in counts if counts[e]]
    return len(distinct) >= 3 and any(e in counts for e in ORG)


def nt(t):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).split())


# ---------------- CIF index ----------------
cif = {}
for c in CIFS:
    cod = os.path.basename(c)[:-4]
    t = open(c, errors="ignore").read()
    m = re.search(r"_chemical_formula_sum\s+'?([^'\n]+)'?", t)
    cnt = parse_counts(m.group(1)) if m else None
    tm = re.search(r"_publ_section_title\s*\n;\s*\n?(.*?)\n;", t, re.S)
    dm = re.search(r"_journal_paper_doi\s+(\S+)", t)
    cif[cod] = dict(formula=(m.group(1).strip() if m else None), counts=cnt,
                    fsig=(sig(cnt) if cnt else None),
                    info=informative(cnt),
                    title=(" ".join(tm.group(1).split()) if tm else None),
                    doi=(dm.group(1).strip("'\"") if dm else None))

full_idx = defaultdict(list)
for cod, m in cif.items():
    if m["fsig"] and m["info"]:
        full_idx[m["fsig"]].append(cod)
print(f"CIF {len(cif)}；有信息量签名 {len(full_idx)}"
      f"（覆盖 {sum(len(v) for v in full_idx.values())} 个结构）")


def paper_title(txt):
    """skip journal headers / 'contents available at' boilerplate"""
    lines = [l.strip() for l in txt.splitlines() if len(l.strip()) > 20]
    bad = ("journal", "contents", "available", "elsevier", "doi", "www.", "http",
           "received", "accepted", "click", "sciencedirect", "advance", "abstract")
    cands = []
    for l in lines[:25]:
        low = l.lower()
        if any(b in low for b in bad):
            continue
        if len(l) < 30:
            continue
        cands.append(l)
        if len(cands) >= 3:
            break
    return nt(cands[0]) if cands else ""


title_idx = defaultdict(list)
for cod, m in cif.items():
    if m["title"]:
        n = nt(m["title"])
        if len(n) > 25:
            title_idx[n].append(cod)


def paper_tokens(txt, limit=400000):
    """informative Mn-halide formula tokens with occurrence counts"""
    toks = Counter()
    for m in TOK.finditer(txt[:limit]):
        tok = m.group(0)
        if STOP.match(tok) or len(tok) < 5:
            continue
        cnt = parse_counts(tok)
        if not cnt or not informative(cnt):
            continue
        toks[sig(cnt)] += 1
    return toks


def main():
    F = pd.read_csv(os.path.join(WS, "02_extracted/mn_all_facts_long.csv"))
    valued = set(F[F.field.isin(["emission_nm", "plqy_pct"])].pdf)

    rows = []
    for t in TXT:
        base = os.path.basename(t)[:-4] + ".pdf"
        txt = open(t, errors="ignore").read()
        toks = paper_tokens(txt)
        hit = {s: full_idx[s] for s in toks if s in full_idx}
        # title path
        pt = paper_title(txt)
        tscore, tcods = 0.0, []
        if pt:
            best, sc = None, 0.0
            for tt, cl in title_idx.items():
                r = difflib.SequenceMatcher(None, pt, tt).ratio()
                if r > sc:
                    best, sc = cl, r
            if sc >= 0.72:
                tscore, tcods = sc, best
        dois = {re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d.lower()).rstrip(".")
                for d in DOI_RE.findall(txt[:6000])}

        if len(hit) == 1:
            tier, cods = "A", list(hit.values())[0]
        elif len(hit) > 1:
            tier, cods = "B", sorted({c for v in hit.values() for c in v})
        elif tcods:
            tier, cods = "T", tcods
        else:
            tier, cods = "C", []
        rows.append(dict(pdf=base, tier=tier, n_sig=len(toks), n_hit=len(hit),
                         n_structs=len(cods), cods=json.dumps(cods),
                         sigs=json.dumps({k: v for k, v in hit.items()}),
                         title_score=round(tscore, 3),
                         has_value=base in valued,
                         n_pages=txt.count("\f") + 1))

    D = pd.DataFrame(rows)
    print(f"\n论文 {len(D)}")
    print(D.tier.value_counts().to_string())
    v = D[D.has_value]
    print(f"\n有光学数值 {len(v)} 篇，其中可链接 {int((v.tier != 'C').sum())} 篇")
    for tier in ("A", "T", "B"):
        s = v[v.tier == tier]
        st = set()
        for c in s.cods:
            st.update(json.loads(c))
        print(f"  tier {tier}: {len(s)} 篇 → {len(st)} 个结构")

    # tier A 的结构去重
    stA = set()
    for c in D[(D.tier == "A") & D.has_value].cods:
        stA.update(json.loads(c))
    print(f"\n★ Tier A（化合物级无歧义）且有数值 → {len(stA)} 个结构")
    print(f"  当前建模标签只有 55 个结构有发射 / 54 个有 PLQY")
    print(f"  其中 Br 家族: ", end="")
    fam = {}
    for cod in stA:
        m = cif[cod]
        h = [x for x in HAL if m["counts"] and x in m["counts"]]
        fam[",".join(h) if h else "none"] = fam.get(",".join(h) if h else "none", 0) + 1
    print(fam)

    D.to_csv(os.path.join(WS, "02_extracted/paper_compound_links.csv"), index=False)
    print(f"\nwrote paper_compound_links.csv")


if __name__ == "__main__":
    main()
