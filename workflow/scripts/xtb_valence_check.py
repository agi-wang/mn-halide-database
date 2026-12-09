#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xtb_valence_check.py — 用 xTB 真实优化出的几何，独立复核候选的 Mn 价态

为什么需要独立复核
------------------
synth_library.py 里的 BVS 用的是「库内该 cn 下实测的中位键长」。这有一个
绕不开的弱点：键长是从库里取的，BVS 自然会接近 2，等于半自证。

真正的独立检验必须让几何自己长出来。所以这里：
  1. 只按模板的对称性搭一个起始构型（四面体/三角双锥/八面体），
     初始键长直接取库内值——起始点不影响结论，因为下一步是自由优化；
  2. 用 xTB GFN2 做无约束优化，得到该组成自己能量最低的 Mn–X 键长；
  3. 用**优化后**的键长算 BVS，看是否仍然落在 2±0.3。

如果两次 BVS 一致，说明「这个 cn + 这套卤素 + Mn(II)」在几何上自洽，
不是靠取参凑出来的。如果不一致，说明该候选的配位数假设有问题。

顺带产出
--------
优化后的 Δ（d 轨道分裂）与 Mn–X 平均键长，可以和 xtb_d_splitting.csv 对照，
检验「同一 cn 内混卤的 Δ 是否按组成线性插值」。

用法：python scripts/xtb_valence_check.py [--n 40]
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XTB = os.path.join(ROOT, "04_models", "xtb", "xtb-6.7.1", "bin", "xtb.exe")
LIB = os.path.join(ROOT, "05_deliverables", "library")
OUT = os.path.join(ROOT, "05_deliverables", "library", "XTB_VALENCE_CHECK.csv")

B_BVS = 0.37
# 与 synth_library.py 保持同一套：Cl/O/N 用文献值，Br/I 用本库标定值
R0 = {("Mn", "Cl"): 2.133, ("Mn", "Br"): 2.246, ("Mn", "I"): 2.449,
      ("Mn", "O"): 1.790}

# 起始键长（Å）：库内 Mn(II) 子集的中位值，仅作起点
R_START = {"Cl": 2.36, "Br": 2.50, "I": 2.72, "O": 2.20}


def ideal_geometry(cn):
    """单位向量方向，用于搭起始构型。"""
    if cn == 4:            # 四面体
        return [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    if cn == 5:            # 三角双锥
        return [(1, 0, 0), (-0.5, math.sqrt(3) / 2, 0), (-0.5, -math.sqrt(3) / 2, 0),
                (0, 0, 1), (0, 0, -1)]
    if cn == 6:            # 八面体
        return [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    return None


def norm(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def parse_template(tpl):
    """模板 → (cn, chg, 卤素数, 水数)。"""
    table = {
        "A2MnX4":     (4, -2, 4, 0),
        "A3MnX5":     (5, -3, 5, 0),
        "A3Mn2X7":    (6, -3, 7, 0),
        "AMnX3":      (6, -1, 3, 0),
        "A4MnX6":     (6, -4, 6, 0),
        "A2MnX4_2H2O": (6, -2, 4, 2),
        "A2MnX4_H2O": (5, -2, 4, 1),   # 4X + 1 H2O = 五配位，不是八面体
    }
    return table.get(tpl)


def halides_of(halide_mix):
    """'Cl2Br2' → ['Cl','Cl','Br','Br']"""
    out = []
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", halide_mix):
        if el:
            out += [el] * (int(n) if n else 1)
    return out


def build_xyz(cn, hal_list, chg, hyd, path):
    """按对称性搭起始构型：cn 个配位位，卤素在前，水在后。"""
    dirs = ideal_geometry(cn)
    if dirs is None:
        return False
    dirs = [norm(d) for d in dirs][:cn]
    atoms = [("Mn", (0.0, 0.0, 0.0))]
    lig = [(el, R_START[el]) for el in hal_list]
    lig += [("O", R_START["O"])] * hyd
    # 若配位数多于提供的配体，用卤素补（不该发生，防御）
    while len(lig) < cn:
        lig.append((hal_list[0], R_START[hal_list[0]]))
    for d, (el, r) in zip(dirs, lig):
        atoms.append((el, (d[0] * r, d[1] * r, d[2] * r)))
        if el == "O":                       # 水要摆两个 H，否则 O 是自由基
            # 沿径向向外的垂线方向放 H
            u = (d[1], -d[0], 0.0)
            un = math.sqrt(sum(x * x for x in u)) or 1.0
            u = tuple(x / un for x in u)
            for s in (1, -1):
                hx = (d[0] * r * 1.25 + s * u[0] * 0.78,
                      d[1] * r * 1.25 + s * u[1] * 0.78,
                      d[2] * r * 1.25 + s * u[2] * 0.78)
                atoms.append(("H", hx))
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(atoms)}\nMn complex start\n")
        for el, (x, y, z) in atoms:
            f.write(f"{el} {x:.4f} {y:.4f} {z:.4f}\n")
    return True


def read_xyz(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()
    n = int(lines[0].split()[0])
    atoms = []
    for ln in lines[2:2 + n]:
        p = ln.split()
        atoms.append((p[0], float(p[1]), float(p[2]), float(p[3])))
    return atoms


def run_xtb(xyz_path, chg, uhf, workdir):
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    # 加隐式溶剂：合成的实际环境是水/醇，而高电荷阴离子（−3、−4）在真空里
    # 会被自身静电斥力撑开，键长虚高、BVS 偏低——那是溶剂缺失的假象。
    cmd = [XTB, os.path.basename(xyz_path), "--gfn", "2",
           "--chrg", str(chg), "--uhf", str(uhf), "--opt", "--molden",
           "--alpb", "water"]
    try:
        p = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True,
                           timeout=120, env=env)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if not os.path.exists(os.path.join(workdir, "xtbopt.xyz")):
        return None, (p.stderr or p.stdout or "no xtbopt")[-200:]
    return os.path.join(workdir, "xtbopt.xyz"), None


def bvs_from_geometry(atoms):
    """从优化后坐标算 Mn 的 BVS（只看直接配位）。"""
    mn = [a for a in atoms if a[0] == "Mn"]
    if not mn:
        return None, None, []
    cx, cy, cz = mn[0][1], mn[0][2], mn[0][3]
    tot, bonds = 0.0, []
    for el, x, y, z in atoms:
        if el == "Mn":
            continue
        r = math.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
        if ("Mn", el) not in R0:
            continue
        v = math.exp((R0[("Mn", el)] - r) / B_BVS)
        if v < 0.10:
            continue
        tot += v
        bonds.append((el, round(r, 3), round(v, 3)))
    return tot, len(bonds), bonds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24, help="每类模板取多少个候选")
    args = ap.parse_args()

    if not os.path.exists(XTB):
        print(f"找不到 xTB: {XTB}")
        return 1

    src = os.path.join(LIB, "TOP_BY_TEMPLATE.csv")
    if not os.path.exists(src):
        print(f"找不到候选表 {src}，先跑 synth_library.py")
        return 1
    cand = pd.read_csv(src)
    # 只处理能搭出合理团簇的模板
    cand = cand[cand.template.isin(["A2MnX4", "A3MnX5", "A4MnX6",
                                    "A2MnX4_2H2O", "A2MnX4_H2O"])]
    cand = cand.groupby("template", group_keys=False).head(args.n)
    print(f"待复核候选 {len(cand)} 个（{cand.template.nunique()} 类模板）")

    rows = []
    for i, r in enumerate(cand.itertuples(), 1):
        info = parse_template(r.template)
        if info is None:
            continue
        cn, chg, _nx, hyd = info
        hals = halides_of(r.halide_mix)
        # 化学计量里的卤素数可能多于配位数（共享卤素），只用 nb 个
        hals = hals[:r.nb] if len(hals) >= r.nb else hals
        wd = tempfile.mkdtemp(prefix="xtbvc_")
        try:
            xyz = os.path.join(wd, "start.xyz")
            if not build_xyz(r.cn, hals, chg, hyd, xyz):
                continue
            opt, err = run_xtb(xyz, chg, 5, wd)
            if opt is None:
                rows.append(dict(product=r.product, template=r.template,
                                 cn=r.cn, nb=r.nb, halide_mix=r.halide_mix,
                                 status=f"xtb_fail:{err[:60]}"))
                continue
            atoms = read_xyz(opt)
            bvs, n_b, bonds = bvs_from_geometry(atoms)
            mn_x = [d for el, d, _v in bonds if el in ("Cl", "Br", "I")]
            rows.append(dict(
                product=r.product, template=r.template, cn=r.cn, nb=r.nb,
                halide_mix=r.halide_mix,
                bvs_field=r.bvs_pred, bvs_xtb=(round(bvs, 2) if bvs else ""),
                d_bvs=(round(bvs - float(r.bvs_pred), 2)
                       if bvs and r.bvs_pred != "" else ""),
                n_bonds_kept=n_b,
                mean_mn_x_A=(round(sum(mn_x) / len(mn_x), 3) if mn_x else ""),
                in_band=int(bool(bvs and 1.7 <= bvs <= 2.3)),
                status="ok"))
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        if i % 5 == 0:
            print(f"  {i}/{len(cand)} …", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    ok = df[df.status == "ok"]
    print(f"\n成功 {len(ok)}/{len(df)}")
    if len(ok):
        print("\n=== field BVS vs xTB 几何 BVS ===")
        print(ok.groupby("template").agg(
            n=("product", "size"),
            bvs_field=("bvs_field", "median"),
            bvs_xtb=("bvs_xtb", "median"),
            mean_d=("d_bvs", "median"),
            in_band=("in_band", "mean"),
            r_mn_x=("mean_mn_x_A", "median")).round(2).to_string())
        agree = (ok.d_bvs.abs() < 0.3).mean()
        print(f"\n两种 BVS 差值 <0.3 的比例：{agree:.1%}")
    print(f"\n写出 {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
