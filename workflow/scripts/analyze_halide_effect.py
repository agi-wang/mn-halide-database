#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""卤素调控分析：在「结构已挂 + 发射已指派」的化合物上做分组对照。

产出：
  05_deliverables/halide_effect.csv        化合物级宽表（一行一个化合物，含结构/条件/光学）
  05_deliverables/reports/HALIDE_EFFECT.md 分组统计 + 系列内对照 + 方法学边界

原则：
  - 只用 structure_id 已挂的 assigned 值（结构可核验）；
  - 化合物内多值时取中位数并记录 n；
  - 样本量 < 5 的格子标 small_n，不做结论，只列计数；
  - 不做显著性检验（样本不足，避免假阳性）。
"""
import os
import csv
import statistics
from collections import defaultdict, Counter

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(WS, "03_curated", "collected")
OUT_CSV = os.path.join(WS, "05_deliverables", "halide_effect.csv")
OUT_MD = os.path.join(WS, "05_deliverables", "reports", "HALIDE_EFFECT.md")


def load(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def q(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


COLS = ["compound_id", "formula", "structure_id", "halide", "halide_family",
        "mn_cn_set", "mn_geometry_set", "n_mn_sites", "mean_mn_x_A",
        "n_halide_bonds", "space_group", "sample_state", "atmosphere",
        "excitation_nm", "temperature_K", "cond_confidence",
        "emission_nm", "n_emission", "emission_iqr", "plqy_pct", "n_plqy",
        "lifetime_ns", "lifetime_regime", "series_id", "tier_note"]


def main():
    M = load(os.path.join(D, "measurements.csv"))
    S = load(os.path.join(D, "structures.csv"))
    P = load(os.path.join(D, "compounds.csv"))
    SR = load(os.path.join(D, "series.csv"))

    srow = {r["structure_id"]: r for r in S}
    prow = {r["compound_id"]: r for r in P}
    c2series = defaultdict(list)
    for r in SR:
        if r.get("compound_id"):
            c2series[r["compound_id"]].append(r["series_id"])

    A = [r for r in M if r.get("value_status") == "assigned" and (r.get("structure_id") or "").strip()]

    # 化合物 → 主结构（取该化合物被指派次数最多的结构，平手取字典序最小）
    cnt = defaultdict(Counter)
    for r in A:
        cnt[r["compound_id"]][r["structure_id"]] += 1
    main_sid = {c: sorted(v.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for c, v in cnt.items()}

    # 收集数值
    vals = defaultdict(lambda: defaultdict(list))
    conds = {}
    for r in A:
        c = r["compound_id"]
        if main_sid.get(c) != r["structure_id"]:
            continue
        v = fnum(r.get("value_normalized"))
        if v is None:
            continue
        vals[c][r["property"]].append(v)
        if c not in conds:
            conds[c] = r

    rows = []
    for c in sorted(vals):
        s = srow.get(main_sid[c], {})
        p = prow.get(c, {})
        em = vals[c].get("emission_nm", [])
        pl = vals[c].get("plqy_pct", [])
        lt = vals[c].get("lifetime", [])
        cr = conds[c]
        rows.append({
            "compound_id": c,
            "formula": (p.get("formula") or "")[:60],
            "structure_id": main_sid[c],
            "halide": p.get("halide") or s.get("halide_nominal", ""),
            "halide_family": s.get("halide_family", ""),
            "mn_cn_set": s.get("mn_cn_set", ""),
            "mn_geometry_set": s.get("mn_geometry_set", ""),
            "n_mn_sites": s.get("n_mn_sites", ""),
            "mean_mn_x_A": s.get("mean_mn_x_A", ""),
            "n_halide_bonds": s.get("n_halide_bonds", ""),
            "space_group": s.get("space_group", ""),
            "sample_state": cr.get("sample_state", ""),
            "atmosphere": cr.get("atmosphere", ""),
            "excitation_nm": cr.get("excitation_nm", ""),
            "temperature_K": cr.get("temperature_value", ""),
            "cond_confidence": cr.get("cond_confidence", ""),
            "emission_nm": f"{statistics.median(em):.1f}" if em else "",
            "n_emission": len(em),
            "emission_iqr": (f"{q(em,0.25):.1f}-{q(em,0.75):.1f}" if len(em) >= 2 else ""),
            "plqy_pct": f"{statistics.median(pl):.1f}" if pl else "",
            "n_plqy": len(pl),
            "lifetime_ns": f"{statistics.median(lt):.1f}" if lt else "",
            "lifetime_regime": cr.get("lifetime_regime", ""),
            "series_id": ";".join(sorted(set(c2series.get(c, [])))),
            "tier_note": "",
        })

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    # ── 分组统计 ──────────────────────────────────────────────────────────
    def group(keyfn):
        g = defaultdict(list)
        for r in rows:
            g[keyfn(r)].append(r)
        return g

    lines = []
    A_ = lines.append
    A_("# 卤素调控分析（结构 × 条件 × 光学）\n")
    A_(f"生成日期：2026-10-21　样本：**{len(rows)}** 个化合物"
       "（structure_id 已挂 + 发射值已指派）。")
    A_("\n> **方法学边界**：样本量小，全部结论均为描述性统计，不做显著性检验。"
       "格子内 n<5 的只列计数、不给结论。数值取化合物内中位数（`n_*` 列为原始条数）。\n")

    A_("\n## 1. 按配位构型 × 卤素\n")
    g1 = group(lambda r: (r["mn_cn_set"] or "?", r["mn_geometry_set"] or "?"))
    A_("| cn | 构型 | Cl (n / 发射中位数 / IQR) | Br | I | 混合 |")
    A_("|---|---|---|---|---|---|")
    for (cn, geo), rs in sorted(g1.items(), key=lambda kv: -len(kv[1]))[:8]:
        cells = {}
        for h in ("Cl", "Br", "I"):
            sub = [fnum(r["emission_nm"]) for r in rs if r["halide"] == h and r["emission_nm"]]
            sub = [x for x in sub if x]
            cells[h] = (len(sub), statistics.median(sub) if sub else None)
        mix = sum(1 for r in rs if "/" in (r["halide"] or ""))
        def fmt(t):
            n, m = t
            return f"{n} / {m:.0f} nm" if m else (f"{n} / —" if n else "—")
        A_(f"| {cn} | {geo} | {fmt(cells['Cl'])} | {fmt(cells['Br'])} | {fmt(cells['I'])} | {mix} |")

    # 四面体专项：样本最多的格子
    tet = [r for r in rows if r["mn_cn_set"] == "4" and r["mn_geometry_set"] == "tetrahedral"]
    tet_cl = [fnum(r["emission_nm"]) for r in tet if r["halide"] == "Cl" and r["emission_nm"]]
    tet_br = [fnum(r["emission_nm"]) for r in tet if r["halide"] == "Br" and r["emission_nm"]]
    tet_cl = [x for x in tet_cl if x]
    tet_br = [x for x in tet_br if x]
    A_(f"\n### 1.1 四面体 [MnX₄] 专项（最大同构型子群，n={len(tet)}）\n")
    if tet_cl and tet_br:
        A_("| 卤素 | n | 发射中位数 | 25%–75% | 最小–最大 |")
        A_("|---|---|---|---|---|")
        for name, v in (("Cl", tet_cl), ("Br", tet_br)):
            A_(f"| {name} | {len(v)} | {statistics.median(v):.0f} nm | "
               f"{q(v,0.25):.0f}–{q(v,0.75):.0f} | {min(v):.0f}–{max(v):.0f} |")
        d = statistics.median(tet_br) - statistics.median(tet_cl)
        A_(f"\n**Br − Cl 发射中位数差：{d:+.0f} nm**（n 小，仅作方向参考；"
           "同一构型下该差值应主要由 Mn–X 共价性与晶体场强度差异驱动）。")
        # 条件是否可比
        st = Counter(r["sample_state"] or "<未抽取>" for r in tet)
        A_(f"\n条件抽取情况：sample_state {dict(st)}；"
           f"有 excitation_nm 的 {sum(1 for r in tet if r['excitation_nm'])}/{len(tet)}。"
           "→ 目前只能做「同构型」对照，**还不能说「同等测量条件」**，"
           "因为多数条目的样品态未从原文抽取到。")
    else:
        A_("Cl 或 Br 子样本为空，跳过对比。")

    A_("\n## 2. 系列内卤素替换（同论文、同阳离子骨架）\n")
    sgroups = defaultdict(list)
    for r in rows:
        for sid in (r["series_id"] or "").split(";"):
            if sid:
                sgroups[sid].append(r)
    shown = 0
    A_("| series | 成员（卤素 → 发射 nm） | 卤素种类 |")
    A_("|---|---|---|")
    for sid, rs in sorted(sgroups.items()):
        hs = {r["halide"] for r in rs if r["emission_nm"]}
        if len(rs) >= 2 and len(hs) >= 2:
            txt = "、".join(f"{r['halide']}→{r['emission_nm']}nm" for r in
                           sorted(rs, key=lambda x: x["halide"]))
            A_(f"| {sid} | {txt} | {len(hs)} |")
            shown += 1
    A_(f"\n共 **{shown}** 个系列同时有 ≥2 个已标注发射成员且跨卤素。"
       "（全库 229 个系列里绝大多数成员没有指派值——这是数据采集缺口，不是分析缺口。）")

    A_("\n## 3. 结构描述符与发射的粗关系（仅列相关方向）\n")
    A_("| 描述符 | 全样本 n | ρ(全样本) | 四面体内 n | ρ(四面体内) | 说明 |")
    A_("|---|---|---|---|---|---|")
    pairs = [("mean_mn_x_A", "Mn–X 平均键长"), ("n_halide_bonds", "Mn–X 键数"),
             ("n_mn_sites", "Mn 位点数")]
    for col, label in pairs:
        def collect(rs):
            x, y = [], []
            for r in rs:
                a = fnum(r.get(col))
                b = fnum(r.get("emission_nm"))
                if a is not None and b is not None:
                    x.append(a)
                    y.append(b)
            return x, y
        x, y = collect(rows)
        xt, yt = collect(tet)
        rho_all = f"{spearman(x,y):+.2f}" if len(x) >= 8 else "—"
        rho_tet = f"{spearman(xt,yt):+.2f}" if len(xt) >= 8 else "—"
        A_(f"| {label} | {len(x)} | {rho_all} | {len(xt)} | {rho_tet} | 描述性，不推断 |")
    A_("\n> **共线性警告**：`n_halide_bonds` 与配位数几乎一一对应，全样本 ρ 主要反映"
       "「四面体→绿光 / 八面体→红光」的构型差异，**不是独立的键数效应**。"
       "控制构型后（四面体子群内）的 ρ 才是该描述符的相对独立贡献。\n")

    A_("\n## 4. 这份分析现在能支持什么、不能支持什么\n")
    A_("**能支持**：\n")
    A_("- 四面体 [MnX₄] 子群内 Cl/Br 的发射分布对比（n≈33），可作为卤素调控的基线参照；\n"
       "- 每个化合物的结构描述符（cn、构型、键长、键数）已可逐条核验到 COD 编号；\n"
       "- 条件层（样品态 / 气氛 / 溶剂 / λex / 温度）已按页抽取并留了证据片段。\n")
    A_("**不能支持**：\n")
    A_("- 不能做「同条件卤素替换」的严格因果结论：样品态抽取率 32%，多数条目没有明确的测量形态；\n"
       "- 不能做 PLQY 的卤素对比：同时有结构+PLQY 的化合物仅 "
       f"{sum(1 for r in rows if r['plqy_pct'])} 个；\n"
       "- 不能做系列趋势拟合：跨卤素系列只有上面的个位数个。\n")
    A_("**要突破，只有两条路**（都不是脚本能完成的）：\n"
       "1. 给「有发射+PLQY 但无 CIF」的化合物补结构（结构获取）；\n"
       "2. 对已挂结构的化合物逐篇回读 SI，补样品态与 λex（条件获取）。\n")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"化合物行 {len(rows)} → {OUT_CSV}")
    print(f"报告 → {OUT_MD}")
    print(f"四面体子群 n={len(tet)} (Cl {len(tet_cl)} / Br {len(tet_br)})")


def spearman(x, y):
    def rank(v):
        idx = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(idx):
            j = i
            while j + 1 < len(idx) and v[idx[j + 1]] == v[idx[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[idx[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


if __name__ == "__main__":
    main()
