#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CIF -> coordination-field descriptors for the Mn emitter structures.

Parses every .cif in mnbr-full-data/cifs/, computes Mn-centered structural
descriptors that physically govern Mn(II) d-d / ligand-field emission:
  - coordination number (CN) around Mn
  - Mn-X bond lengths (X = first-shell ligands) -> mean/min/max/std
  - Mn-halide distance (the key ligand-field / nephelauxetic descriptor)
  - mean Pauling electronegativity of the coordinating atoms
  - ligand composition (halide vs N/O vs C counts)
  - shortest Mn-Mn distance (Mn-Mn interaction probe)
  - number of crystallographically distinct Mn sites

Output: cif_descriptors.csv  (one row per cod_id)
"""
import os, re, math, glob, csv, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idem

CIF_DIR = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '01_structures/cifs')
OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts/cif_descriptors.csv')

# Pauling electronegativities (relevant elements)
EN = {"F":3.98,"O":3.44,"Cl":3.16,"N":3.04,"Br":2.96,"I":2.66,
      "S":2.58,"Se":2.55,"C":2.55,"P":2.19,"H":2.20,"Mn":1.55,
      "As":2.18,"Si":1.90,"B":2.04}
HALIDES = {"F","Cl","Br","I"}
LIGANDS = {"F","Cl","Br","I","O","N","S","Se","C","P","As"}  # excluding Mn,H
# spectrochemical series rank (higher = stronger ligand field -> larger splitting -> blue-shift)
LF = {"I":1.0,"Br":2.0,"S":2.5,"Se":2.3,"C":2.5,"P":2.6,"Cl":3.0,"F":4.0,"O":4.5,"N":4.5}
# covalent radii (Angstrom) for bond-cutoff detection
RCOV = {"Mn":1.39,"Br":1.14,"Cl":0.99,"I":1.33,"F":0.64,"O":0.66,"N":0.71,
        "C":0.76,"S":1.05,"P":1.07,"Se":1.16,"As":1.19,"H":0.31}
BOND_TOL = 1.30  # bond if d < (r_Mn + r_X) * BOND_TOL

def element(label):
    # Mn1, Br1, C1, N1A, [Mn(H2O)] ... -> try leading element token
    m = re.match(r"([A-Z][a-z]?)", label.strip())
    return m.group(1) if m else ""

def parse_cif(path):
    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()
    a=b=c=al=be=ga=None
    sites=[]  # (elem, x,y,z, is_fract)
    # find atom loop
    in_loop=False; cols=[]; mode=None
    for i,ln in enumerate(lines):
        s=ln.strip()
        if s.startswith("_cell_length_a"):
            a=float(re.search(r"([-0-9.]+)", s).group(1))
        elif s.startswith("_cell_length_b"):
            b=float(re.search(r"([-0-9.]+)", s).group(1))
        elif s.startswith("_cell_length_c"):
            c=float(re.search(r"([-0-9.]+)", s).group(1))
        elif s.startswith("_cell_angle_alpha"):
            al=float(re.search(r"([-0-9.]+)", s).group(1))
        elif s.startswith("_cell_angle_beta"):
            be=float(re.search(r"([-0-9.]+)", s).group(1))
        elif s.startswith("_cell_angle_gamma"):
            ga=float(re.search(r"([-0-9.]+)", s).group(1))
        if s.startswith("loop_"):
            in_loop=True; cols=[]; continue
        if in_loop:
            if s.startswith("_"):
                cols.append(s)
                continue
            elif s=="" or s.startswith("data_") or s.startswith("#"):
                in_loop=False; continue
            # data row in loop
            if cols and not s.startswith("_"):
                toks=s.split()
                if len(toks) < len(cols): 
                    # possibly continuation; skip safety
                    if not s.startswith("_"): 
                        pass
                # map
                row=dict(zip(cols,toks))
                if "_atom_site_label" in row:
                    lbl=row.get("_atom_site_label","")
                    el=element(lbl)
                    if "_atom_site_fract_x" in row:
                        try:
                            x=float(re.sub(r"\(.*\)","",row["_atom_site_fract_x"]))
                            y=float(re.sub(r"\(.*\)","",row["_atom_site_fract_y"]))
                            z=float(re.sub(r"\(.*\)","",row["_atom_site_fract_z"]))
                            sites.append((el,x,y,z,True))
                            continue
                        except: pass
                    if "_atom_site_Cartn_x" in row:
                        try:
                            x=float(re.sub(r"\(.*\)","",row["_atom_site_Cartn_x"]))
                            y=float(re.sub(r"\(.*\)","",row["_atom_site_Cartn_y"]))
                            z=float(re.sub(r"\(.*\)","",row["_atom_site_Cartn_z"]))
                            sites.append((el,x,y,z,False))
                            continue
                        except: pass
    return a,b,c,al,be,ga,sites

def cell_matrix(a,b,c,al,be,ga):
    al,be,ga=map(math.radians,[al,be,ga])
    ca,cb,cg=math.cos(al),math.cos(be),math.cos(ga)
    sg=math.sqrt(1-ca**2-cb**2-cg**2+2*ca*cb*cg)
    T=np.array([[a, b*cg, c*cb],
                [0, b*sg, c*(ca-cb*cg)/sg],
                [0, 0,    c*math.sqrt(1-cb**2)/sg]])
    return T

def featurize(path):
    a,b,c,al,be,ga,sites=parse_cif(path)
    if not sites or None in (a,b,c,al,be,ga):
        return None
    T=cell_matrix(a,b,c,al,be,ga)
    cart=[]
    for el,x,y,z,isf in sites:
        if isf:
            v=T@np.array([x,y,z])
        else:
            v=np.array([x,y,z])
        cart.append((el,v))
    mn=[(el,v) for el,v in cart if el=="Mn"]
    lig=[(el,v) for el,v in cart if el in LIGANDS]
    if not mn: return None
    per_mn=[]
    for mel,mv in mn:
        bonded=[]
        for lel,lv in lig:
            if lel not in RCOV: continue
            d=float(np.linalg.norm(mv-lv))
            rc=RCOV["Mn"]+RCOV[lel]
            if d < rc*BOND_TOL and d > 0.5:
                bonded.append((lel,d))
        if not bonded:
            per_mn.append((0,[],[])); continue
        cn=len(bonded)
        els=[e for e,_ in bonded]
        ds=np.array([d for _,d in bonded])
        hal=[d for e,d in bonded if e in HALIDES]
        en=[EN.get(e,2.0) for e,_ in bonded]
        per_mn.append((cn, ds, {"hal":hal,"en":en,"els":els}))
    # aggregate across Mn sites (mean; also keep max-CN primary)
    cns=[c for c,_,_ in per_mn]
    all_dists=np.concatenate([d for _,d,_ in per_mn]) if any(d.size for _,d,_ in per_mn) else np.array([])
    hal_dists=np.concatenate([info["hal"] for _,_,info in per_mn if info["hal"]]) if any(info["hal"] for _,_,info in per_mn) else np.array([])
    all_en=np.concatenate([info["en"] for _,_,info in per_mn if info["en"]]) if any(info["en"] for _,_,info in per_mn) else np.array([])
    # ligand composition (over all Mn shells)
    lig_counts={}
    for _,_,info in per_mn:
        for e in info["els"]:
            lig_counts[e]=lig_counts.get(e,0)+1
    # distortion: coefficient of variation of bonded Mn-X distances; ligand-field score
    all_bond=np.concatenate([d for _,d,_ in per_mn]) if any(d.size for _,d,_ in per_mn) else np.array([])
    mn_x_cov=round(float(all_bond.std()/all_bond.mean()),4) if all_bond.size and all_bond.mean()>0 else ""
    # ligand-field score: mean spectrochemical rank over bonded ligands
    lf_vals=[]
    for _,d,info in per_mn:
        for e in info["els"]:
            lf_vals.append(LF.get(e,2.5))
    lf_score=round(float(np.mean(lf_vals)),4) if lf_vals else ""
    # Mn-Mn shortest
    mn_mn=min((float(np.linalg.norm(u-v)) for i,(e,u) in enumerate(mn) for (e2,v) in mn[i+1:]), default=999.0)
    res={
        "n_mn_sites":len(mn),
        "mn_cn_mean":round(float(np.mean(cns)),3),
        "mn_cn_max":int(max(cns)) if cns else 0,
        "mn_x_dist_mean":round(float(all_dists.mean()),4) if all_dists.size else "",
        "mn_x_dist_min":round(float(all_dists.min()),4) if all_dists.size else "",
        "mn_x_dist_max":round(float(all_dists.max()),4) if all_dists.size else "",
        "mn_x_dist_std":round(float(all_dists.std()),4) if all_dists.size else "",
        "halo_dist_mean":round(float(hal_dists.mean()),4) if hal_dists.size else "",
        "ligand_en_mean":round(float(all_en.mean()),4) if all_en.size else "",
        "n_halide_lig":sum(lig_counts.get(x,0) for x in HALIDES),
        "n_oxynit_lig":lig_counts.get("O",0)+lig_counts.get("N",0),
        "n_carbon_lig":lig_counts.get("C",0),
        "mn_mn_min_dist":round(mn_mn,4) if mn_mn<900 else "",
        "mn_x_cov":mn_x_cov,
        "lf_score":lf_score,
        "has_br":int("Br" in lig_counts),"has_cl":int("Cl" in lig_counts),
        "has_i":int("I" in lig_counts),"has_f":int("F" in lig_counts),
    }
    return res

def main():
    fp = idem.fingerprint(os.path.join(CIF_DIR, "*.cif"), extra=[__file__])
    if idem.should_skip("featurize_cifs", fp, [OUT]):
        print(f"[skip] {OUT} 已是最新（指纹 {fp}）")
        return
    files=sorted(glob.glob(os.path.join(CIF_DIR,"*.cif")))   # 排序：遍历顺序不影响产物
    rows=[]; failed=[]
    for p in files:
        cid=os.path.basename(p)[:-4]
        try:
            r=featurize(p)
            if r is None:
                failed.append(cid); continue
            r["cod_id"]=cid
            rows.append(r)
        except Exception as e:
            failed.append(cid)
    cols=["cod_id","n_mn_sites","mn_cn_mean","mn_cn_max","mn_x_dist_mean",
          "mn_x_dist_min","mn_x_dist_max","mn_x_dist_std","halo_dist_mean",
          "ligand_en_mean","mn_x_cov","lf_score","n_halide_lig","n_oxynit_lig",
          "n_carbon_lig","mn_mn_min_dist","has_br","has_cl","has_i","has_f"]
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader(); w.writerows(rows)
    idem.atomic_write_text(OUT, buf.getvalue())
    idem.mark_done("featurize_cifs", fp, [OUT])
    print(f"parsed OK: {len(rows)} | failed/skipped: {len(failed)}")
    print(f"saved: {OUT}")

if __name__=="__main__":
    main()
