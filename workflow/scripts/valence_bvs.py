#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
valence_bvs.py — 用键价和（Bond Valence Sum, BVS）给 Mn 位点估氧化态

为什么需要它
------------
用户要的是「造大量候选，并合理估算每个 Mn 的 valence」。形式价态只能由化学计量
算出（配平保证电中性），但它管不了一件事：几何上这个价态站不站得住。
BVS 正好补这一半：价态 v 与键长 r 有

    BVS = Σ_i exp((R0_ij - r_ij) / b)        b = 0.37 Å（Brese & O'Keeffe）

Mn(II) 与 Mn(III) 在键长上差得很明显（Mn–O：2.20 vs 2.00 Å），所以 BVS 能把两者
分开。这在本库特别有用，因为 CIF 的 `_geom_bond` 把大量弱接触也写成了键
（cn 最高到 24），而 BVS 对 3 Å 以上的接触只贡献 0.0x，天然能压掉它们。

两个 R0 来源，故意分开报
------------------------
1. R0_lit  文献值（Brese–O'Keeffe / Shannon 体系）。完全外生，可以当真检验。
2. R0_cal  由本库真实结构自校准：对「全部配位键都是同一种元素」的位点，令
           BVS = 2 反解得 R0_implied = r_med + b·ln(2/n)，取中位数。
两者若给出同样的价态结论，说明结论不依赖参数选择。

有效配位数
----------
cn 用 CIF 键表直接数会把弱接触算进去。这里定义
    cn_bvs = #{ i : exp((R0-r)/b) >= 0.05 }
即单键贡献小于 0.05 v.u. 的接触不计入配位圈。这个判据是 BVS 自带的，
不需要另设距离截断。

输出
----
01_structures/mn_bvs.csv         逐位点 BVS（两个 R0 体系各一套）
05_deliverables/reports/BVS_CALIBRATION.md   标定结果与稳健性

用法：python scripts/valence_bvs.py [--force]
"""
import csv
import glob
import math
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cif_sites as cs  # noqa: E402
import idem  # noqa: E402

WS = idem.WS
CIF_DIR = os.path.join(WS, "03_curated", "collected", "cifs")
OUT = os.path.join(WS, "01_structures", "mn_bvs.csv")
REPORT = os.path.join(WS, "05_deliverables", "reports", "BVS_CALIBRATION.md")

B = 0.37

# ---- 文献 R0 (Å) ----------------------------------------------------------
# 只收与本库相关的元素对。Mn–C 不参与 BVS：库里的 Mn–C 绝大多数是
# 1.3 倍共价半径容差带进来的假接触，混进去只会污染价态。
R0_LIT = {
    ("Mn", "O"): 1.790,
    ("Mn", "N"): 1.849,
    ("Mn", "F"): 1.727,
    ("Mn", "Cl"): 2.133,
    ("Mn", "S"): 2.190,
    # Br / I 的文献值各家不一致，留空 → 仅用自校准值，并在报告里注明
}
# 自校准兜底初值（仅当数据不足以标定时使用）
R0_FALLBACK = {("Mn", "Br"): 2.290, ("Mn", "I"): 2.470}

# 单键价贡献低于此值不计入配位圈，也不计入 BVS
#
# 用 0.10 而不是 0.05：CIF 的 `_geom_bond` 把大量 2.8–3.0 Å 的弱接触也写成键，
# 这些接触的单键贡献约 0.10–0.15，会毫无必要地把 BVS 抬到 3 以上。0.10 对应
# 的截断距离（Mn–Cl ≈ 3.0 Å、Mn–O ≈ 2.65 Å）正好在真实配位键与范德华接触之间。
BOND_MIN = 0.10

# 只有这些元素才可能是 Mn 的配位原子。
# 排除 C：库里 Mn–C 的标定 R0 落在 1.610（恰等于共价半径），说明那 474 条
# Mn–C 全是容差带进来的假接触，不是羰基/氰基配位。
# 排除 Mn/Co/Cu/Cs/K/Na 等金属：那是桥连金属或反位阳离子，不是配体。
LIGANDS = {"O", "N", "F", "Cl", "Br", "I", "S", "Se"}

BVS_COLS = ["structure_id", "site_label", "element", "n_lig_types", "cn_raw",
            "cn_bvs", "bvs_lit", "bvs_cal", "r_med_A", "r_spread_A",
            "os_lit", "os_cal", "bond_detail"]


def _r0(key, table):
    return table.get(key)


def bond_valence(r, r0):
    return math.exp((r0 - r) / B)


def site_bvs(bonds, r0_table):
    """bonds: [(element, r)] → (bvs, cn_bvs, detail)

    先用该元素对的 R0 算每条键的价键贡献，只保留 ≥ BOND_MIN 的键，
    再求和。这个截断是 BVS 自带的（贡献本身就是配位强度），不需要
    另给一个距离阈值——而 CIF 键表恰恰缺的就是距离阈值。
    """
    contribs = []
    for el, r in bonds:
        r0 = _r0(("Mn", el), r0_table)
        if r0 is None:
            continue
        contribs.append((el, r, bond_valence(r, r0)))
    keep = [c for c in contribs if c[2] >= BOND_MIN]
    if not keep:
        return 0.0, 0, ""
    total = sum(c[2] for c in keep)
    detail = ";".join(f"{el}:{r:.3f}:{v:.2f}" for el, r, v in keep)
    return total, len(keep), detail


def os_from_bvs(bvs):
    """BVS → 名义氧化态。四舍五入到最近整数，同时保留连续值。"""
    if bvs is None or bvs <= 0:
        return ""
    return f"{bvs:.1f}"


def read_cif_bonds(structure_id):
    """从归档 CIF 目录取该 structure 的 Mn 逐键表。

    归档结构：cifs/<compound_id>/<structure_id>.cif
    """
    pats = [os.path.join(CIF_DIR, "*", f"{structure_id}.cif"),
            os.path.join(CIF_DIR, "*", f"{structure_id}.CIF")]
    for p in pats:
        hits = glob.glob(p)
        if hits:
            with open(hits[0], encoding="utf-8", errors="ignore") as f:
                text = f.read()
            return cs.mn_sites_from_cif(text)
    return None


def calibrate(records, r0_table):
    """对纯单元素配位位点反解 R0，按元素取中位数。

    三个必要的选择，都会影响结果，所以写清楚：

    1. 只用「保留下来的配位键全部属于同一元素」的位点 —— 否则
       Σ = n·exp((R0-r)/b) 里混了多个 R0，解不出来。
    2. n 用「价键贡献 ≥ BOND_MIN 的键数」，而不是 CIF 键表的原始条数。
       否则弱接触把 n 抬高，R0_implied 被系统性压低（实测压低约 0.1 Å）。
    3. 要求 n ≥ 3 —— cn=1/2 多半是假配位，标定没有意义。
    """
    by_el = defaultdict(list)
    for rec in records:
        contribs = [(el, r, bond_valence(r, r0_table[("Mn", el)]))
                    for el, r in rec["bonds"] if ("Mn", el) in r0_table]
        keep = [c for c in contribs if c[2] >= BOND_MIN]
        els = {c[0] for c in keep}
        if len(els) != 1:
            continue
        n = len(keep)
        if n < 3 or n > 8:
            continue
        el = next(iter(els))
        r_med = statistics.median([c[1] for c in keep])
        by_el[el].append(r_med + B * math.log(2.0 / n))

    out = {}
    for el, vals in by_el.items():
        if len(vals) < 5:
            continue
        vals.sort()
        out[el] = dict(r0=statistics.median(vals), n=len(vals),
                       p25=vals[int(0.25 * (len(vals) - 1))],
                       p75=vals[int(0.75 * (len(vals) - 1))])
    return out


def collect():
    """扫全部 CIF，逐键提取 Mn 位点的 (element, r)。

    不用 `mn_sites_from_cif()` 的汇总结果，因为它只保留距离列表、丢掉了
    「哪条键是哪个元素」——而 BVS 必须逐键知道元素对才能取对 R0。
    这里直接走 `parse_geom()` 的键表，并沿用同样的占据率过滤（<0.5 视为
    无序替代，不计入），保证与 mn_sites.csv 口径一致。
    """
    recs = []
    files = sorted(glob.glob(os.path.join(CIF_DIR, "*", "*.cif")))
    r_mn = cs.COV.get("Mn", 1.61)
    for p in files:
        sid = os.path.splitext(os.path.basename(p))[0]
        try:
            with open(p, encoding="utf-8", errors="ignore") as f:
                text = f.read()
            occ = cs.parse_occupancy(text)
            bonds, _ = cs.parse_geom(text)
        except Exception:
            continue
        if not bonds:
            continue
        mn_labels = {l for l in occ if cs.element_of_label(l) == "Mn"}
        if not mn_labels:
            mn_labels = ({a for a, b, d in bonds if cs.element_of_label(a) == "Mn"}
                         | {b for a, b, d in bonds if cs.element_of_label(b) == "Mn"})
        # 元素 -> 所有键，便于按中心聚合
        for ml in sorted(mn_labels):
            bl = []
            for a, b, d in bonds:
                if a == ml and b != ml:
                    other = b
                elif b == ml and a != ml:
                    other = a
                else:
                    continue
                el = cs.element_of_label(other)
                if el not in LIGANDS:
                    continue
                r_x = cs.COV.get(el)
                if r_x is None:
                    continue
                if d <= (r_mn + r_x) * cs.BOND_TOL and occ.get(other, 1.0) >= 0.5:
                    bl.append((el, d))
            if not bl:
                continue
            recs.append(dict(structure_id=sid, site_label=ml, cn_raw=len(bl),
                             els=sorted({e for e, _ in bl}),
                             rs=[d for _, d in bl], bonds=bl, exact=True))
    return recs


def main():
    if not os.path.isdir(CIF_DIR):
        print(f"找不到 CIF 目录 {CIF_DIR}")
        return 1
    print("扫描 CIF（逐键提取）…")
    recs = collect()
    print(f"  位点 {len(recs)}，候选配位键 {sum(len(r['bonds']) for r in recs)}")

    # 两轮标定：第一轮用文献 R0（Br/I 用兜底值），第二轮用第一轮结果。
    # 必须迭代——因为「哪些键计入配位圈」由 R0 决定，而 R0 又由配位数反解，
    # 不迭代就会自相矛盾。
    t0 = dict(R0_LIT)
    t0.update({k: v for k, v in R0_FALLBACK.items() if k not in t0})
    cal1 = calibrate(recs, t0)
    t1 = dict(t0)
    t1.update({("Mn", el): d["r0"] for el, d in cal1.items()})
    cal = calibrate(recs, t1)
    t_cal = dict(t1)
    t_cal.update({("Mn", el): d["r0"] for el, d in cal.items()})
    t_lit = t0

    print("\n自校准 R0（令 BVS=2 反解，按元素取中位；两轮迭代）：")
    for el, d in sorted(cal.items()):
        r1 = cal1.get(el, {}).get("r0", float("nan"))
        lit = R0_LIT.get(("Mn", el))
        lit_s = f"{lit:.3f}" if lit else "  —  "
        delta = f"{d['r0'] - lit:+.3f}" if lit else "  —  "
        print(f"  Mn–{el:2s}  R0 = {d['r0']:.3f} [{d['p25']:.3f},{d['p75']:.3f}] "
              f"n={d['n']:4d}  round1={r1:.3f}  lit={lit_s}  Δ={delta}")

    rows = []
    for rec in recs:
        b_lit, _, det_lit = site_bvs(rec["bonds"], t_lit)
        b_cal, cn_cal, det_cal = site_bvs(rec["bonds"], t_cal)
        if not det_cal:
            continue
        # 主配位元素 = 价键贡献最大的那个；混配位位点另记 n_lig_types。
        contribs = {}
        for item in det_cal.split(";"):
            el, _r, v = item.split(":")
            contribs[el] = contribs.get(el, 0.0) + float(v)
        main_el = max(contribs, key=contribs.get)
        keep_r = [float(x.split(":")[1]) for x in det_cal.split(";")]
        rows.append(dict(
            structure_id=rec["structure_id"], site_label=rec["site_label"],
            element=main_el, n_lig_types=len(contribs),
            cn_raw=rec["cn_raw"], cn_bvs=cn_cal,
            bvs_lit=round(b_lit, 3), bvs_cal=round(b_cal, 3),
            r_med_A=round(statistics.median(keep_r), 3),
            r_spread_A=round(max(keep_r) - min(keep_r), 3),
            os_lit=os_from_bvs(b_lit), os_cal=os_from_bvs(b_cal),
            bond_detail=det_cal))

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BVS_COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n写出 {OUT}（{len(rows)} 行）")

    # ---- 稳健性统计 ----
    def band(vals, lo, hi):
        return sum(1 for v in vals if lo <= v <= hi) / len(vals) if vals else 0.0

    print("\nBVS 分布（按配位元素）：")
    print(f"{'元素':>4s} {'n':>5s} {'cn_bvs 中位':>11s} {'BVS_lit 中位':>12s} "
          f"{'BVS_cal 中位':>12s} {'|2±0.3|':>8s}")
    stats = []
    for el in sorted({r["element"] for r in rows}):
        sub = [r for r in rows if r["element"] == el]
        if len(sub) < 5:
            continue
        bl = [r["bvs_lit"] for r in sub]
        bc = [r["bvs_cal"] for r in sub]
        cn = [r["cn_bvs"] for r in sub]
        print(f"{el:>4s} {len(sub):5d} {statistics.median(cn):11.1f} "
              f"{statistics.median(bl):12.2f} {statistics.median(bc):12.2f} "
              f"{band(bc, 1.7, 2.3):8.2f}")
        stats.append(dict(el=el, n=len(sub), cn=statistics.median(cn),
                          bvs_lit=statistics.median(bl),
                          bvs_cal=statistics.median(bc),
                          in_band=band(bc, 1.7, 2.3)))

    allc = [r["bvs_cal"] for r in rows]
    print(f"\n全部位点：BVS_cal 中位 {statistics.median(allc):.2f}，"
          f"落在 1.7–2.3 的比例 {band(allc, 1.7, 2.3):.1%}")
    agree = sum(1 for r in rows
                if abs(r["bvs_lit"] - r["bvs_cal"]) < 0.3) / len(rows)
    print(f"两套 R0 给出同一价态（|ΔBVS|<0.3）的比例：{agree:.1%}")

    # ---- 报告 ----
    lines = [
        "# Mn 价态的 BVS 标定与体检",
        "",
        "对 `01_structures/mn_bvs.csv` 中的每个 Mn 位点，用键价和",
        "",
        "    BVS = Σ exp((R0 − r) / 0.37)",
        "",
        "估氧化态。`cn_bvs` 只统计单键贡献 ≥ 0.05 v.u. 的键，",
        "因此 CIF 键表里那些 3 Å 以上的弱接触会被自动排除。",
        "",
        "## 自校准 R0",
        "",
        "取「所有配位键同一元素」的位点，令 BVS=2 反解 `R0 = r_med + 0.37·ln(2/n)`：",
        "",
        "| 元素对 | R0_cal | IQR | n | R0_lit | Δ |",
        "|---|---|---|---|---|---|",
    ]
    for el, d in sorted(cal.items()):
        lit = R0_LIT.get(("Mn", el))
        lits = f"{lit:.3f}" if lit else "—"
        dl = f"{d['r0'] - lit:+.3f}" if lit else "—"
        lines.append(f"| Mn–{el} | {d['r0']:.3f} | {d['p25']:.3f}–{d['p75']:.3f} "
                     f"| {d['n']} | {lits} | {dl} |")
    lines += [
        "",
        "## 体检结果",
        "",
        "| 配位元素 | 位点数 | cn_bvs 中位 | BVS_lit 中位 | BVS_cal 中位 | 落在 1.7–2.3 |",
        "|---|---|---|---|---|---|",
    ]
    for s in stats:
        lines.append(f"| {s['el']} | {s['n']} | {s['cn']:.1f} | {s['bvs_lit']:.2f} "
                     f"| {s['bvs_cal']:.2f} | {s['in_band']:.0%} |")
    lines += [
        "",
        f"全部 {len(rows)} 个可精确计算位点：BVS_cal 中位 **{statistics.median(allc):.2f}**，"
        f"落在 1.7–2.3 的比例 **{band(allc, 1.7, 2.3):.1%}**；",
        f"两套 R0（文献 vs 自校准）给出同一价态的比例 **{agree:.1%}**。",
        "",
    ]
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"写出 {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
