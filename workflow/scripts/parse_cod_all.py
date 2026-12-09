#!/usr/bin/env python3
"""Parse all 794 downloaded COD Mn+Br CIFs into a single parameters+bibliographic CSV.

Captures cell params, Z, space group, formula, composition counts, R factors,
publication title/journal/year/volume/pages/authors, and a DOI extracted from the
file text. Also flags hybrid (organic-containing) vs inorganic, and emitter candidacy.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import os, re, csv, glob, json
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CIFDIR = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '01_structures/cifs'))

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\)\]\'\"\;]+")

def strip_quotes(v):
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
        return v[1:-1]
    return v

def num(v):
    if v is None:
        return None
    v = re.sub(r"\(.*?\)", "", str(v)).strip()  # drop esd like 17.4314(6)
    try:
        return float(v)
    except ValueError:
        return None

def parse_cif(text):
    data = {}
    lines = text.split("\n")
    n = len(lines)
    i = 0
    in_loop = False
    loop_tags = []
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1; continue
        if s.startswith("data_"):
            i += 1; continue
        if s == "loop_":
            in_loop = True
            loop_tags = []
            i += 1; continue
        if s.startswith("_"):
            parts = s.split(None, 1)
            tag = parts[0]
            val = parts[1] if len(parts) > 1 else None
            if val is None:
                i += 1
                if i < n and lines[i].strip().startswith(";"):
                    block = []
                    i += 1
                    while i < n and not lines[i].strip().startswith(";"):
                        block.append(lines[i]); i += 1
                    i += 1  # skip closing ;
                    val = "\n".join(block)
                elif i < n:
                    val = strip_quotes(lines[i])
                    i += 1
                else:
                    val = ""
            else:
                # value on same line -> consume current line
                i += 1
                val = strip_quotes(val)
            if in_loop:
                if tag not in loop_tags:
                    loop_tags.append(tag)
                data.setdefault(tag, []).append(val)
            else:
                data[tag] = val
            # a new _ tag outside loop closes loop
            if in_loop and i < n and not lines[i].strip().startswith("_") and lines[i].strip() != "loop_":
                # begin loop value rows
                pass
            continue
        # loop value row (no _ prefix)
        if in_loop and loop_tags:
            # distribute this row across loop_tags
            cols = s.split()
            for t, c in zip(loop_tags, cols):
                data.setdefault(t, []).append(strip_quotes(c))
            i += 1; continue
        # non-loop stray line or loop boundary
        if s.startswith("_") is False and (s == "" or s.startswith(";") is False):
            # could be end of loop
            if in_loop and (s.startswith("_") is False) and s != "loop_":
                # likely closing
                in_loop = False
                loop_tags = []
        i += 1
    return data

def comp_counts(formula):
    # COD formula_sum like "C12 H16 Br4 Mn N2" or "C12H16Br4MnN2"
    # normalize: insert space before element letters after digits
    f = re.sub(r"(?<=\d)(?=[A-Z])", " ", formula)
    counts = {}
    for m in re.finditer(r"([A-Z][a-z]?)(\d*\.?\d*)", f):
        el = m.group(1)
        amt = m.group(2)
        counts[el] = counts.get(el, 0) + (float(amt) if amt else 1)
    return counts

def first(d, *keys, default=None):
    for k in keys:
        if k in d and d[k] not in (None, "", []):
            v = d[k]
            # loop fields come back as lists; take first element for scalar use
            if isinstance(v, list):
                v = v[0] if v else default
            return v
    return default

def first_list(d, *keys, default=None):
    for k in keys:
        if k in d and d[k] not in (None, "", []):
            v = d[k]
            if not isinstance(v, list):
                v = [v]
            return v
    return default

def main():
    files = sorted(glob.glob(os.path.join(CIFDIR, "*.cif")))
    print(f"Parsing {len(files)} CIFs...", flush=True)
    rows = []
    err = 0
    for fp in files:
        cid = os.path.splitext(os.path.basename(fp))[0]
        try:
            text = open(fp, encoding="utf-8", errors="replace").read()
            d = parse_cif(text)
        except Exception as e:
            rows.append({"cod_id": cid, "parse_error": str(e)})
            err += 1
            continue
        d = parse_cif(text)
        formula = first(d, "_chemical_formula_sum", default="")
        if isinstance(formula, list):
            formula = " ".join(formula)
        counts = comp_counts(formula) if formula else {}
        mn = counts.get("Mn", 0)
        br = counts.get("Br", 0)
        c = counts.get("C", 0)
        n_ = counts.get("N", 0)
        o = counts.get("O", 0)
        title = first(d, "_publ_section_title", default="")
        if isinstance(title, list):
            title = " ".join(title)
        title = re.sub(r"\s+", " ", title).strip()
        journal = first(d, "_journal_name_full", default="")
        if isinstance(journal, list):
            journal = " ".join(journal)
        authors = first_list(d, "_publ_author_name", default=[])
        authors = "; ".join(authors)
        sg = first(d, "_space_group_name_H-M", "_symmetry_space_group_name_H-M", default="")
        if isinstance(sg, list):
            sg = " ".join(sg)
        sg = sg.strip()
        doi = ""
        m = DOI_RE.search(text)
        if m:
            doi = m.group(0).rstrip(".")
        rows.append({
            "cod_id": cid,
            "formula_sum": formula,
            "n_Mn": mn, "n_Br": br, "n_C": c, "n_N": n_, "n_O": o,
            "is_hybrid": 1 if c > 0 else 0,
            "a": num(first(d, "_cell_length_a")),
            "b": num(first(d, "_cell_length_b")),
            "c": num(first(d, "_cell_length_c")),
            "alpha": num(first(d, "_cell_angle_alpha")),
            "beta": num(first(d, "_cell_angle_beta")),
            "gamma": num(first(d, "_cell_angle_gamma")),
            "volume": num(first(d, "_cell_volume")),
            "Z": num(first(d, "_cell_formula_units_Z")),
            "space_group": sg,
            "R1_gt": num(first(d, "_refine_ls_R_factor_gt")),
            "wR2_gt": num(first(d, "_refine_ls_wR_factor_gt")),
            "R1_all": num(first(d, "_refine_ls_R_factor_all")),
            "publ_title": title,
            "journal": journal,
            "year": first(d, "_journal_year", default=""),
            "volume_no": first(d, "_journal_volume", default=""),
            "page_first": first(d, "_journal_page_first", default=""),
            "page_last": first(d, "_journal_page_last", default=""),
            "authors": authors,
            "doi": doi,
            "chemical_name": first(d, "_chemical_name_systematic", "_chemical_name_common", default=""),
        })
        if (len(rows) + err) % 150 == 0:
            print(f"  parsed {len(rows)+err}/{len(files)}", flush=True)
    # write
    out = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '00_raw/cod/cod_mnbr_all.csv')
    cols = ["cod_id","formula_sum","n_Mn","n_Br","n_C","n_N","n_O","is_hybrid",
            "a","b","c","alpha","beta","gamma","volume","Z","space_group",
            "R1_gt","wR2_gt","R1_all","publ_title","journal","year","volume_no",
            "page_first","page_last","authors","doi","chemical_name"]
    with idem.atomic_text(out, encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # summary
    tot = len(rows)
    hybrid = sum(1 for r in rows if r.get("is_hybrid") == 1)
    with_doi = sum(1 for r in rows if r.get("doi"))
    with_title = sum(1 for r in rows if r.get("publ_title"))
    with_sg = sum(1 for r in rows if r.get("space_group"))
    with_R = sum(1 for r in rows if r.get("R1_gt") is not None)
    print(f"Parsed {tot} CIFs -> {out}")
    print(f"  hybrid(organic-containing): {hybrid}")
    print(f"  with DOI text: {with_doi}")
    print(f"  with publication title: {with_title}")
    print(f"  with space group: {with_sg}")
    print(f"  with R1: {with_R}")
    # emitter heuristic: Mn-Br coordination = Mn present & Br>=? all have Mn+Br; narrow to 4/6 Br? Mark n_Br distribution
    brdist = Counter()
    for r in rows:
        brdist[r.get("n_Br")] += 1
    print("  n_Br distribution:", dict(sorted(brdist.items(), key=lambda x:(x[0] is None,x[0]))))
    # save json too
    with idem.atomic_text(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '00_raw/cod/cod_mnbr_all.json'), encoding="utf-8") as f:
        json.dump(rows, f, indent=1, ensure_ascii=False)

if __name__ == "__main__":
    main()
