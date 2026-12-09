#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Per-COD-structure emission-label curation.

Problem: mn_all_master.emission_nm is the paper-level *first* emission value
regex-matched from the whole article, which is wrong when a paper reports several
Mn compounds. Here we, for each COD structure:
  1. mine the compound/complex names from the CIF itself
     (_publ_section_title, _chemical_name_systematic) + cod_mnbr_all.chemical_name
  2. locate those anchor tokens in the paper's full text
  3. read the emission wavelength from the paragraph that actually describes THIS
     compound (resolving multi-compound papers instead of first-match)
Output: cod_emission_curated.csv  (cod_id, doi, old_emission, curated_emission, status)
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import os, re, glob, csv
import pandas as pd
import numpy as np

ROOT=str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
COD=os.path.join(ROOT,"cod_mnbr_all")
TXT=str(__import__("pathlib").Path(__file__).resolve().parents[1] / '02_extracted/pdf_text')
OUT=str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_features/cod_emission_curated.csv')

EMISSION_PAT=re.compile(
    r"(?:photoluminescen\w*|luminescen\w*|emission|emitted|λ\s*em|lambda\s*em)"
    r"[^%\d\n]{0,90}?(\d{3}(?:\.\d+)?)\s*nm", re.I)

STOP=set("bis tri tetra hexa octa di mu of and the a an iupac systematic cation "
          "anion complex compound salt crystal structure new synthesis luminescent "
          "fluorescent emission photoluminescence bromide chloride iodide fluoride "
          "manganate manganese ii two three four five six metal organic hybrid "
          "lead perovskite thermochromic mechanoluminescent".split())

def norm(s):
    return str(s).strip().lower().rstrip(".").rstrip(")").rstrip(";").strip()

def tokens(s):
    if not isinstance(s,str): return []
    return [w.lower() for w in re.findall(r"[A-Za-z]{4,}", s) if w.lower() not in STOP]

def cif_names(cid):
    p=os.path.join(COD,str(cid)+".cif")
    if not os.path.exists(p): return ""
    t=open(p,encoding="utf-8",errors="ignore").read()
    out=[]
    m=re.search(r"_publ_section_title\s*\n;(.*?);",t,re.S); 
    if m: out.append(m.group(1))
    m=re.search(r"_chemical_name_systematic\s*\n;(.*?);",t,re.S)
    if m: out.append(m.group(1))
    return " ".join(out)

def main():
    cod=pd.read_csv(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '00_raw/cod/cod_mnbr_all.csv'))
    master=pd.read_csv(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '02_extracted/mn_all_master.csv'))
    for df in (cod,master): df["doi_n"]=df["doi"].map(norm)
    msub=master.drop_duplicates("doi_n")[["doi_n","pdf","emission_nm","plqy_pct"]]
    # map doi -> master row
    doi2master={r["doi_n"]:r for _,r in msub.iterrows()}

    rows=[]
    stats={"single":0,"matched":0,"multi_unmatched":0,"no_emission":0,
           "no_text":0,"changed":0}
    for _,r in cod.iterrows():
        cid=r["cod_id"]; doi=r["doi_n"]
        mr=doi2master.get(doi)
        if mr is None:
            continue
        pdf=mr["pdf"]; old=mr["emission_nm"]
        tpath=os.path.join(TXT,pdf[:-4]+".txt")
        if not os.path.exists(tpath):
            stats["no_text"]+=1; continue
        text=open(tpath,encoding="utf-8",errors="ignore").read()
        # anchor tokens
        anchors=set(tokens(cif_names(cid)))
        if isinstance(r.get("chemical_name"),str): anchors|=set(tokens(r["chemical_name"]))
        # all emission hits with position
        hits=[(m.start(),float(m.group(1))) for m in EMISSION_PAT.finditer(text)]
        if not hits:
            stats["no_emission"]+=1
            # keep the paper-level label rather than drop it
            rows.append({"cod_id":cid,"doi":doi,"old_emission":old,
                         "curated_emission":(old if pd.notna(old) else ""),
                         "status":"no_emission_in_text_fallback"})
            continue
        if len(hits)==1:
            stats["single"]+=1
            cur=hits[0][1]
            rows.append({"cod_id":cid,"doi":doi,"old_emission":old,
                         "curated_emission":cur,"status":"single"})
            if pd.notna(old) and abs(cur-old)>1: stats["changed"]+=1
            continue
        # multiple emissions: score each by anchor overlap in a window
        best=None; bestscore=-1
        for pos,val in hits:
            win=text[max(0,pos-400):pos+400].lower()
            score=sum(1 for a in anchors if a in win)
            if score>bestscore: bestscore=score; best=val
        if bestscore>0:
            stats["matched"]+=1
            rows.append({"cod_id":cid,"doi":doi,"old_emission":old,
                         "curated_emission":best,"status":"matched_multi"})
            if pd.notna(old) and abs(best-old)>1: stats["changed"]+=1
        else:
            stats["multi_unmatched"]+=1
            rows.append({"cod_id":cid,"doi":doi,"old_emission":old,
                         "curated_emission":hits[0][1],"status":"multi_unmatched"})

    cols=["cod_id","doi","old_emission","curated_emission","status"]
    # final safety: never drop a valid old label
    for r in rows:
        if r["curated_emission"]=="" and pd.notna(r["old_emission"]):
            r["curated_emission"]=r["old_emission"]
            r["status"]=r["status"]+"_usefallback"
    with idem.atomic_text(OUT, encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)
    print("wrote:",OUT)
    print("total coded structures with master doi:",len(rows))
    for k,v in stats.items(): print(f"  {k}: {v}")
    curated=[r for r in rows if r["curated_emission"]!=""]
    print("structures with a curated emission value:",len(curated))
    print("labels changed vs paper-first:",stats["changed"])

if __name__=="__main__":
    main()
