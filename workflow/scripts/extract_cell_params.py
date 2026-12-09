# -*- coding: utf-8 -*-
"""
只为归因分析需要的 100 多个结构补 cell 参数，用来构造用户框架里点名的两个因素：
  Crystal packing -> 晶体密度 density (g/cm3) 与重原子数密度
  Mn-Mn distance / concentration -> 平均 Mn···Mn 间距 (V/(Z*n_Mn))^(1/3)

不重新扫全库，只读分析表里出现的 cod。
"""
from __future__ import annotations
import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIFD = os.path.join(ROOT, "01_structures/cifs")
MINE = os.path.join(ROOT, "05_deliverables/mining")

AW = {"C": 12.011, "H": 1.008, "B": 10.81, "N": 14.007, "O": 15.999, "F": 18.998,
      "P": 30.974, "S": 32.06, "Cl": 35.45, "K": 39.098, "Mn": 54.938, "Fe": 55.845,
      "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Br": 79.904,
      "Ag": 107.868, "Cd": 112.414, "I": 126.904, "Cs": 132.905, "Pb": 207.2,
      "Sb": 121.76, "Sn": 118.71, "Rb": 85.468, "Na": 22.99, "Li": 6.94,
      "Al": 26.982, "Ga": 69.723, "In": 114.818, "Bi": 208.98, "Cr": 51.996,
      "V": 50.942, "Ti": 47.867, "Zr": 91.224, "Mo": 95.95, "W": 183.84,
      "As": 74.922, "Se": 78.971, "Si": 28.085, "Ge": 72.63, "B": 10.81}

NUM = r"[-+]?\d*\.?\d+(?:\(\d+\))?"


def num(s: str) -> float | None:
    m = re.match(NUM, s.strip())
    if not m:
        return None
    return float(re.sub(r"\(.*\)", "", m.group(0)))


def parse_formula(f: str) -> dict[str, float]:
    out: dict[str, float] = {}
    i = 0
    while i < len(f):
        c = f[i]
        if c.isupper():
            j = i + 1
            if j < len(f) and f[j].islower():
                el, j = f[i:j + 1], j + 1
            else:
                el = c
            k = j
            while k < len(f) and (f[k].isdigit() or f[k] == "."):
                k += 1
            n = float(f[j:k]) if k > j else 1.0
            out[el] = out.get(el, 0.0) + n
            i = k
        else:
            i += 1
    return out


def molar_mass(f: str) -> tuple[float, int, int]:
    el = parse_formula(f)
    mw = sum(AW.get(e, 0.0) * n for e, n in el.items())
    heavy = sum(n for e, n in el.items() if e != "H")
    n_mn = el.get("Mn", 0.0)
    return mw, int(round(heavy)), int(round(n_mn))


def triclinic_volume(a, b, c, al, be, ga) -> float:
    ca, cb, cg = (math.cos(math.radians(x)) for x in (al, be, ga))
    return a * b * c * math.sqrt(max(0.0, 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg))


def read_cif(path: str) -> dict:
    txt = ""
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for i, line in enumerate(fh):
            txt += line
            if i > 400:
                break
    def g(tag, cast=num):
        m = re.search(rf"{tag}\s+({NUM})", txt)
        return cast(re.sub(r"\(.*\)", "", m.group(1))) if m else None
    out = {}
    out["a"] = g("_cell_length_a")
    out["b"] = g("_cell_length_b")
    out["c"] = g("_cell_length_c")
    out["alpha"] = g("_cell_angle_alpha")
    out["beta"] = g("_cell_angle_beta")
    out["gamma"] = g("_cell_angle_gamma")
    out["volume"] = g("_cell_volume")
    out["Z"] = g(r"_cell_formula_units_Z")
    m = re.search(r"_chemical_formula_sum\s+['\"]?([^'\"\n]+)", txt)
    out["formula"] = m.group(1).strip() if m else ""
    m = re.search(r"_symmetry_space_group_name_H-M\s+['\"]?([^'\"\n]+)", txt)
    out["sg"] = m.group(1).strip() if m else ""
    if not out["volume"] and all(out[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")):
        out["volume"] = triclinic_volume(out["a"], out["b"], out["c"],
                                         out["alpha"], out["beta"], out["gamma"])
    return out


def main() -> None:
    import csv
    src = os.path.join(MINE, "STRUCTURE_ANALYSIS_TABLE.csv")
    with open(src, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    cids = [r["cod"] for r in rows]
    print(f"需要补 cell 参数的结构 {len(cids)} 个")

    out = []
    miss = 0
    for cid in cids:
        p = os.path.join(CIFD, f"{cid}.cif")
        if not os.path.exists(p):
            miss += 1
            continue
        try:
            c = read_cif(p)
        except Exception:
            miss += 1
            continue
        V, Z, f = c.get("volume"), c.get("Z"), c.get("formula")
        rec = dict(cod=cid, sg=c.get("sg", ""), Z=Z, volume=V,
                   a=c.get("a"), b=c.get("b"), c=c.get("c"), formula=f)
        if V and Z and f:
            mw, heavy, n_mn = molar_mass(f)
            if mw > 0:
                rec["density"] = round(Z * mw / (0.60221 * V), 3)
                rec["heavy_per_A3"] = round(Z * heavy / V, 5)
                if n_mn:
                    rec["mn_per_A3"] = round(Z * n_mn / V, 6)
                    rec["mn_mn_est"] = round((V / (Z * n_mn)) ** (1 / 3), 3)
        out.append(rec)

    dst = os.path.join(MINE, "CELL_PARAMS.csv")
    keys = ["cod", "sg", "Z", "volume", "a", "b", "c", "formula",
            "density", "heavy_per_A3", "mn_per_A3", "mn_mn_est"]
    with open(dst, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    ok = sum(1 for r in out if r.get("density"))
    print(f"[ok] {dst}  写入 {len(out)} 行，其中密度可算 {ok} 行，缺 CIF {miss} 个")


if __name__ == "__main__":
    main()
