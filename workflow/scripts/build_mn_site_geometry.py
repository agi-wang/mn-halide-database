#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_mn_site_geometry.py — 用 CIF 里作者报告的地键表重建 Mn 位点几何（修 n_mn_sites=0 的假死行）

背景 bug
--------
`cif_sites.element_of_label()` 原用 `^([A-Z][a-z]?)` 取元素，COD 里大量全大写标签
（MN1 / BR2 / CL3）被切成 M / B / C，于是「公式有 Mn、解析出 0 个 Mn 位点」——
审计里那 738 条死行绝大多数是这个原因（其中 7114315 等 CIF 明明带完整 _geom_bond 表）。

本脚本
------
1. 逐结构解析 CIF（优先作者报告的 _geom_bond / _geom_angle，不自行按截断距离猜键）；
2. 产出逐位点表 `01_structures/mn_sites.csv`（补上 schema_v2 里一直空着的 mn_sites）；
3. 产出逐结构汇总 `01_structures/mn_site_geometry.csv`；
4. 回写 `03_curated/collected/structures.csv`：
   - 新增 geom_status / n_mn_sites_v2 / mn_direct_halide_v2 / mn_cn_set / mn_geometry_set / n_mn_sites_src
   - 仅当原 `n_mn_sites` 为 0 或空、而重算 >0 时改写该列（标 src=recount），不覆盖原有非零值
   - `mn_direct_halide` 为空且重算确认有 Mn–X 键时补值；确认「无 Mn–X」只写进 _v2 列，
     保留原列「空=未判定」的语义

幂等：同 CIF → 同输出；重跑不改变字节。运行约 2.5 分钟（4,697 个 CIF）。
用法：python scripts/build_mn_site_geometry.py [--force]
"""
import csv
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cif_sites as cs  # noqa: E402
import idem  # noqa: E402

WS = idem.WS
STRUCT = os.path.join(WS, "03_curated", "collected", "structures.csv")
SITE_OUT = os.path.join(WS, "01_structures", "mn_sites.csv")
GEOM_OUT = os.path.join(WS, "01_structures", "mn_site_geometry.csv")
HAL = ("Cl", "Br", "I", "F")

SITE_COLS = ["structure_id", "site_label", "cn", "geometry", "ligand_elements",
             "direct_halide", "halide_cn", "mean_bond_A", "min_bond_A", "max_bond_A",
             "mean_angle_deg", "n_disorder_alternatives", "bond_lengths_A",
             "x_mn_x_angles_deg", "source"]
GEOM_COLS = ["structure_id", "geom_status", "n_mn_sites_v2", "mn_direct_halide_v2",
             "mn_cn_set", "mn_geometry_set", "n_sites_total", "mn_labels",
             "mn_cn_max", "n_halide_bonds", "mean_mn_x_A"]
NEW_COLS = ["geom_status", "n_mn_sites_v2", "mn_direct_halide_v2", "mn_cn_set",
            "mn_geometry_set", "n_mn_sites_src",
            "mn_cn_max", "n_halide_bonds", "mean_mn_x_A"]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f)), None


def write_csv(rows, path, cols):
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    idem.atomic_write_text(path, buf.getvalue())


def main():
    force = "--force" in sys.argv
    rows, _ = read_csv(STRUCT)
    base_cols = list(rows[0].keys())
    cifs = [os.path.join(WS, r["cif_path"].replace("/", os.sep)) for r in rows]
    fp = idem.fingerprint([STRUCT, os.path.join(WS, "scripts", "cif_sites.py"),
                           os.path.join(WS, "scripts", "build_mn_site_geometry.py")],
                          extra=[str(len(cifs))])
    outputs = [SITE_OUT, GEOM_OUT, STRUCT]
    if not force and idem.should_skip("mn_site_geometry", fp, outputs):
        print("skip (up-to-date)")
        return

    site_rows, geom_rows = [], []
    stat = Counter()
    for r, cif in zip(rows, cifs):
        sid = r["structure_id"]
        try:
            text = open(cif, encoding="utf-8", errors="replace").read()
        except OSError:
            geom_rows.append({"structure_id": sid, "geom_status": "read_error",
                              "n_mn_sites_v2": 0, "mn_direct_halide_v2": "",
                              "mn_cn_set": "", "mn_geometry_set": "",
                              "n_sites_total": 0, "mn_labels": ""})
            stat["read_error"] += 1
            continue

        sites = cs.mn_sites_from_cif(text)
        has_geom = "_geom_bond_distance" in text
        if sites:
            status = "author_reported"
            n = len(sites)
            dh = set()
            for s in sites:
                if s["direct_halide"]:
                    for h in s["direct_halide"].split("/"):
                        dh.add(h)
                sr = dict(s)
                sr["structure_id"] = sid
                site_rows.append({k: sr.get(k, "") for k in SITE_COLS})
        else:
            n = 0
            dh = set()
            status = "no_geom_bond" if not has_geom else "no_mn_bond"
        dh_s = "/".join(sorted(dh))
        cn_set = "/".join(sorted({str(s["cn"]) for s in sites})) if sites else ""
        geo_set = "/".join(sorted({s["geometry"] for s in sites})) if sites else ""
        labels = ";".join(sorted({s["mn_label"] for s in sites})) if sites else ""
        # 可直接入模的数值聚合（每个结构一行）
        cns = [s["cn"] for s in sites if isinstance(s.get("cn"), int)]
        hb = sum(int(s.get("halide_cn") or 0) for s in sites)
        bl = [float(s["mean_bond_A"]) for s in sites if s.get("mean_bond_A")]
        geom_rows.append({"structure_id": sid, "geom_status": status, "n_mn_sites_v2": n,
                          "mn_direct_halide_v2": dh_s, "mn_cn_set": cn_set,
                          "mn_geometry_set": geo_set, "n_sites_total": n, "mn_labels": labels,
                          "mn_cn_max": (max(cns) if cns else ""),
                          "n_halide_bonds": (hb if sites else ""),
                          "mean_mn_x_A": (f"{sum(bl)/len(bl):.3f}" if bl else "")})
        stat[status] += 1
        stat["has_direct_halide" if dh_s else "no_direct_halide"] += 1
        if dh_s and dh_s.split("/")[0] in HAL:
            pass

    write_csv(site_rows, SITE_OUT, SITE_COLS)
    write_csv(geom_rows, GEOM_OUT, GEOM_COLS)

    # ---- 回写 structures.csv ----
    gmap = {g["structure_id"]: g for g in geom_rows}
    fixed = filled = 0
    for r in rows:
        g = gmap.get(r["structure_id"])
        if not g:
            continue
        r["geom_status"] = g["geom_status"]
        r["n_mn_sites_v2"] = g["n_mn_sites_v2"]
        r["mn_direct_halide_v2"] = g["mn_direct_halide_v2"]
        r["mn_cn_set"] = g["mn_cn_set"]
        r["mn_geometry_set"] = g["mn_geometry_set"]
        r["n_mn_sites_src"] = "original"
        for c in ("mn_cn_max", "n_halide_bonds", "mean_mn_x_A"):
            if str(g.get(c, "")) != "":
                r[c] = g[c]
        orig = (r.get("n_mn_sites") or "").strip()
        v2 = int(g["n_mn_sites_v2"] or 0)
        if (orig in ("", "0") or float(orig or 0) == 0) and v2 > 0:
            r["n_mn_sites"] = str(v2)
            r["n_mn_sites_src"] = "recount"
            fixed += 1
        if not (r.get("mn_direct_halide") or "").strip() and g["mn_direct_halide_v2"]:
            r["mn_direct_halide"] = g["mn_direct_halide_v2"]
            filled += 1

    write_csv(rows, STRUCT, base_cols + [c for c in NEW_COLS if c not in base_cols])

    idem.mark_done("mn_site_geometry", fp, outputs,
                   note=f"sites={len(site_rows)} fix0={fixed} fill_halide={filled}")

    print("=" * 70)
    print("Mn 位点几何重建")
    for k, v in sorted(stat.items()):
        print(f"  {k:20} {v}")
    print(f"\n  逐位点行          {len(site_rows)}")
    print(f"  n_mn_sites 由 0 修正 {fixed}")
    print(f"  mn_direct_halide 补值 {filled}")
    print(f"  写出 {SITE_OUT}\n       {GEOM_OUT}\n       {STRUCT}")


if __name__ == "__main__":
    main()
