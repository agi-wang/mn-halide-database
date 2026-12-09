#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_clusters_d.py — 为 D 阶段抽 Mn 局域配位簇（不跑计算）。

目标集（写死可复现，均来自已审数据）：
  1. canonical 监督集里 emission_channel='mn' 的全部 structure_id
     (03_curated/collected/reviewed_structure_properties_expanded.csv)
  2. 05_deliverables/halide_pairs.csv 里出现的 sid_from/sid_to 结构
     （卤素成对系列端点）

方法：gemmi 展开（空间群名→全对称操作，与 build_geom_infer 同机），
对每个独立 Mn 位点切**第一配位层单核簇**——截断 = 共价半径和×1.25
（同 build_geom_infer 判据）；仅保留与 Mn 直接成键的配位原子，
其余 Mn 中心不纳入（多核簇会使 charge/spin_for 电子奇偶模型失真）。
电荷模型 charge = 2 - n_halide（Mn(II) d5 高自旋 mult=6，与既有
clusters_manifest 口径一致），写 04_models/dft_clusters/<sid>_<site>.xyz。

输出：04_models/dft_clusters/*.xyz + clusters_manifest_d.csv
"""
import os, csv, json
import numpy as np
import gemmi

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIF_DIR = os.path.join(WS, "01_structures/cifs")
CANON = os.path.join(WS, "03_curated/collected/reviewed_structure_properties_expanded.csv")
PAIRS = os.path.join(WS, "05_deliverables/halide_pairs.csv")
OUTDIR = os.path.join(WS, "04_models/dft_clusters")
MANIFEST = os.path.join(OUTDIR, "clusters_manifest_d.csv")

R_CLUSTER = 4.6
BOND_TOL = 1.25
COV = {"Mn": 1.39, "F": 0.64, "Cl": 0.99, "Br": 1.14, "I": 1.33,
       "O": 0.66, "N": 0.71, "C": 0.76, "S": 1.02, "P": 1.11,
       "B": 0.85, "H": 0.32}
LIG = set(COV) - {"Mn"}
HALIDE = {"F", "Cl", "Br", "I"}


def expand(st, rng=1):
    ops = list(st.spacegroup.operations()) if st.spacegroup else [gemmi.Op("x,y,z")]
    cell = st.cell
    atoms, centers, pos_seen, lab_seen = [], {}, set(), set()
    for site in st.sites:
        el = site.element.name
        if el == "H":
            continue
        for op in ops:
            f = np.array(op.apply_to_xyz(list(site.fract)), float) % 1.0
            if el == "Mn" and site.label not in lab_seen:
                lab_seen.add(site.label)
                centers[site.label] = f
            key = (site.label, tuple(np.round(f, 4)))
            if key in pos_seen:
                continue
            pos_seen.add(key)
            for i in range(-rng, rng + 1):
                for j in range(-rng, rng + 1):
                    for k in range(-rng, rng + 1):
                        pos = f + np.array([i, j, k])
                        p = cell.orthogonalize(gemmi.Fractional(*pos))
                        atoms.append((el, np.array([p.x, p.y, p.z])))
    return atoms, centers


def targets():
    t = {}
    for r in csv.DictReader(open(CANON, newline="", encoding="utf-8-sig")):
        if r["property"] == "emission_nm" and r.get("emission_channel") == "mn" \
                and r["structure_id"]:
            t.setdefault(r["structure_id"], []).append(
                ("canon_em", r["value_normalized"]))
    for r in csv.DictReader(open(PAIRS, newline="", encoding="utf-8-sig")):
        for k in ("sid_from", "sid_to"):
            if r.get(k):
                t.setdefault(r[k], []).append(("pair", r["property"]))
    return t


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    tset = targets()
    print("target structures:", len(tset))
    rows = []
    for sid, why in sorted(tset.items()):
        cif = os.path.join(CIF_DIR, sid + ".cif")
        if not os.path.exists(cif):
            print("no cif:", sid)
            continue
        try:
            st = gemmi.read_small_structure(cif)
        except Exception as e:
            print("parse fail:", sid, e)
            continue
        atoms, centers = expand(st)
        for lab, cf in centers.items():
            c = st.cell.orthogonalize(gemmi.Fractional(*cf))
            cv = np.array([c.x, c.y, c.z])
            sel = [(el, pos) for el, pos in atoms
                   if el in LIG and 0.05 < float(np.linalg.norm(pos - cv))
                   <= (COV["Mn"] + COV.get(el, 1.0)) * BOND_TOL]
            ce = ["Mn"] + [e for e, _ in sel]
            cc = [cv] + [p for _, p in sel]
            n_hal = sum(1 for e in ce[1:] if e in HALIDE)
            charge = 2 - n_hal
            name = f"{sid}_{lab.replace('?', '')}.xyz"
            with open(os.path.join(OUTDIR, name), "w") as f:
                f.write(f"{len(ce)}\n")
                f.write(f"cod {sid} Mn:{lab} charge {charge} mult 6\n")
                for e, (x, y, z) in zip(ce, cc):
                    f.write(f"{e:>2} {x:12.6f} {y:12.6f} {z:12.6f}\n")
            rows.append({"structure_id": sid, "mn_site": lab,
                         "n_atoms": len(ce), "charge": charge, "mult": 6,
                         "n_halide": n_hal, "xyz": name,
                         "why": ";".join(sorted({w for w, _ in why}))})
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["structure_id", "mn_site", "n_atoms",
                                        "charge", "mult", "n_halide", "xyz", "why"])
        w.writeheader()
        w.writerows(rows)
    print("clusters:", len(rows), "→", MANIFEST)


if __name__ == "__main__":
    main()
