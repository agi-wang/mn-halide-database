#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_collected.py — re-read the delivery tables and check them against
the §10 field spec and against the underlying sources.

No unit tests (per AGENTS.md): re-read and compare, then write a report.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import os, re, json, glob
import pandas as pd
from pathlib import Path
import csv, io, zipfile

ROOT = str(Path(__file__).resolve().parents[1])
WORK = os.path.join(ROOT, "scripts")
D = os.path.join(ROOT, "03_curated", "collected")
rows = []


def check(item, claimed, actual, ok=None):
    good = (claimed == actual) if ok is None else ok
    rows.append((item, claimed, actual, "PASS" if good else "FAIL"))
    return good


SPEC = {
    "structures": ("compound_id structure_id doi paper_compound_id formula "
                   "mn_oxidation_state cation ligand halide_nominal halide_measured "
                   "composition_method cod_id ccdc_id cif_path structure_temperature "
                   "phase mn_site_details structure_source review_status").split(),
    "measurements": ("measurement_id compound_id structure_id sample_id condition_id "
                     "band_id property value_raw unit_raw value_normalized unit_normalized "
                     "method excitation_nm monitoring_nm temperature_value temperature_unit "
                     "sample_state atmosphere solvent concentration emission_assignment doi "
                     "source_file page_table_figure evidence_path value_status reviewer "
                     "notes").split(),
    "series": ("series_id compound_id structure_id condition_id comparison_type "
               "nominal_composition measured_composition treatment controlled_variables "
               "changed_variables source_locator notes").split(),
}


def main():
    review_path=Path(ROOT)/"04_models/audits/structure_property_review/summary.json"
    review=json.loads(review_path.read_text()) if review_path.exists() else {}
    seed=json.loads((Path(D)/"verified_literature/dataset.json").read_text())
    new_structures=sum(not r.get("cod_id") for r in seed["structures"]) if review else 0
    new_values=sum(r["property"] in {"emission_peak_nm","fwhm_nm","plqy_fraction","lifetime_s"} and r["value_kind"]=="reported_measurement" for r in seed["records"]) if review else 0
    phase_materials=set()
    if review:
        with (review_path.parent/"reviewed_links.csv").open() as f:
            phase_materials={r["compound_id"] for r in csv.DictReader(f) if r["compound_id"].startswith("SPR-M-")}
    T = {}
    for name in ("structures", "measurements", "series"):
        p = os.path.join(D, name + ".csv")
        if not os.path.exists(p):
            check(f"{name}.csv 存在", True, False)
            return
        T[name] = pd.read_csv(p, keep_default_na=False)

    for name, spec in SPEC.items():
        t = T[name]
        missing = [c for c in spec if c not in t.columns]
        check(f"{name} 表包含 §10 规定的全部字段", 0, len(missing),
              ok=(not missing))
        if missing:
            rows.append(("  缺失字段", "", ",".join(missing), "FAIL"))
        check(f"{name} 列数 ≥ 规定字段数", f">={len(spec)}", len(t.columns),
              ok=len(t.columns) >= len(spec))

    S, M, SE = T["structures"], T["measurements"], T["series"]
    check("structures 行数（基线 + 新包已核对 CIF）", 4701+new_structures, len(S))
    check("measurements 行数（OA 补全后 + 重解析补抽）", 12159+new_values, len(M))
    check("series 行数（OA 补全后）", 649, len(SE))
    # pending_unassigned.csv 已从裁决后 measurements 重生成：挂账池全判毕=0 行
    check("pending 行数（裁决后基线 + 原文冲突）", 0+int(((M.get("sp_value_kind","")=="source_conflict") & (M.value_status=="pending_page_check")).sum()),
          len(pd.read_csv(os.path.join(D, "pending_unassigned.csv"), keep_default_na=False)))

    # ---- referential integrity
    C = pd.read_csv(os.path.join(D, "compounds.csv"), keep_default_na=False)
    check("compounds 注册表行数（含精读新注册）", 5881+new_structures+len(phase_materials), len(C))
    vr_path = Path(D) / "value_resolution_decisions.json"
    vr_assigned = vr_new = 0
    if vr_path.exists():
        _doc = json.loads(vr_path.read_text())
        _vr = _doc.get("decisions", {})
        vr_assigned = sum(1 for v in _vr.values()
                          if isinstance(v, dict) and v.get("resolution") == "assigned")
        # property_fix 决议类型替换原 assigned 决议时 rt_status 不变：
        # rt_notes 留 [assigned] 应用痕迹的行是被替换者，须计入
        _pf = {k for k, v in _vr.items()
               if isinstance(v, dict) and v.get("resolution") == "property_fix"}
        _notes = M.set_index("measurement_id")["rt_notes"].fillna("")
        vr_assigned += sum(1 for k in _pf
                           if k in _notes.index and "[assigned]" in _notes[k])
        vr_new = _doc.get("_meta", {}).get("coverage_added", 0)
    check("精读覆盖值数", 7698 + vr_new,
          int((M.rt_status.astype(str).str.strip() != "") .sum()) if "rt_status" in M else -1)
    # 基线 3173 = 原 3176 − 3 条旧挂账行本就 rt_status='assigned'（决议重计不增行数）
    check("精读 assigned 值数", 3173 + vr_assigned, int((M.get("rt_status") == "assigned").sum()))
    check("精读及新包注册化合物（MN-R）", 394+new_structures,
          int(C.compound_id.astype(str).str.startswith("MN-R").sum()))
    known = set(C.compound_id)
    bad = set(M[M.compound_id != ""].compound_id) - known
    check("measurements.compound_id 均在注册表中", 0, len(bad), ok=(not bad))
    sids = set(S.structure_id.astype(str))          # 全数字列会被 pandas 推断成 int，统一成 str
    bad2 = set(M.structure_id[M.structure_id != ""].astype(str)) - sids
    check("measurements.structure_id 均在 structures 中", 0, len(bad2), ok=(not bad2))
    bad3 = set(SE.compound_id) - known
    check("series.compound_id 均在注册表中", 0, len(bad3), ok=(not bad3))

    # ---- value sanity
    em = M[(M.property == "emission_nm") & (M.value_status == "reported")]
    check("指派发射值范围 300–1200 nm", True,
          bool(((em.value_raw >= 300) & (em.value_raw <= 1200)).all()))
    pl = M[(M.property == "plqy_pct") & (M.value_status == "reported")]
    check("指派 PLQY 范围 0–100 %", True,
          bool(((pl.value_raw >= 0) & (pl.value_raw <= 100)).all()))
    lf = M[(M.property == "lifetime") & (M.value_status == "reported")]
    check("指派寿命归一化单位均为 ns", True, bool((lf.unit_normalized == "ns").all()))

    # ---- uniqueness / provenance
    check("measurement_id 唯一", len(M), M.measurement_id.nunique())
    check("structure_id 唯一", len(S), S.structure_id.nunique())
    check("全部数值都有来源论文", 0,
          int((M.source_file == "").sum()))
    check("全部数值都有页码", 0, int((M.page == "").sum()))

    # ---- evidence files
    ev = [p for p in M.evidence_path if p and p.endswith(".png")]
    exist = sum(1 for p in ev if os.path.exists(os.path.join(ROOT, p)))
    check("有证据文件且磁盘上存在", len(ev), exist)
    figs = glob.glob(os.path.join(D, "figures/*/*.png"))
    check("figures 目录图片数 > 0", True, len(figs) > 0, ok=len(figs) > 0)
    cifs = glob.glob(os.path.join(D, "cifs/*/*.cif"))
    archived = {(os.path.basename(os.path.dirname(p)), os.path.basename(p)[:-4]) for p in cifs}
    miss = [(str(r.compound_id), str(r.structure_id)) for r in S.itertuples()
            if (str(r.compound_id), str(r.structure_id)) not in archived]
    check("交付包 CIF 覆盖全部结构（每个 structure 都有归档）", 0, len(miss), ok=(not miss))
    check("cifs 归档文件数 ≥ 结构数", ">=4697", len(cifs), ok=len(cifs) >= len(S))

    # ---- against the underlying sources
    V = pd.read_csv(os.path.join(ROOT,"02_extracted/values_long.csv"), keep_default_na=False)
    check("测量行 = 原抽取行 + 新包逐值补录", len(V)+new_values, len(M))
    n_cif_disk = len(glob.glob(os.path.join(ROOT,"01_structures/cifs/*.cif")))
    # 15 个 CIF 无信息量分子式签名（build 口径），不进 structures 表：781 = 796 - 15
    check("structures.cif_path 全部存在", True, all((Path(ROOT)/p).is_file() for p in S.cif_path))
    check("磁盘 CIF 总数（原库 + 新包核对结构）", 4938+new_structures, n_cif_disk)
    if review:
        R=pd.read_csv(os.path.join(D,"reviewed_structure_properties.csv"),keep_default_na=False)
        A=pd.read_csv(review_path.parent/"reviewed_links.csv",keep_default_na=False)
        check("本轮历史链接逐值覆盖",589,len(A))
        check("本轮历史结构覆盖",89,A.sp_original_structure_id.nunique())
        check("审核后目标均有精确身份依据",True,bool((R.sp_review_status=="verified_exact").all()))
        check("审核后目标均为实验观察",True,bool((R.sp_value_kind=="reported_measurement").all()))
        check("审核后目标不含重复主行",True,bool((R.dedup_role=="primary").all()))
        check("审核后目标行数",review["target_rows"],len(R))
        dm=R[R.structure_id.astype(str)=="7133836"]
        check("DMAPH 正交相无525nm/80%混入",True,not bool(((dm.property=="emission_nm") & (dm.value_si==525)).any()) and not bool(((dm.property=="plqy_pct") & (dm.value_si==.8)).any()))
        check("341μs单位修复",.000341,float(R.loc[R.measurement_id=="M012123","value_si"].iloc[0]))
        check("589条引文全部定位",0,len(review["unlocated_quotations"]))
        check("审核目标来源 PDF 全部存在",True,all((Path(ROOT)/p).is_file() for p in R.source_file))

    # ---- report
    n_fail = sum(1 for r in rows if r[3] == "FAIL")
    lines = ["# 采集交付物核验报告", "",
             f"生成自 `scripts/verify_collected.py`（对照 §10 字段规范与源文件重新计算）", "",
             f"**结果：{len(rows)-n_fail} PASS / {n_fail} FAIL**（共 {len(rows)} 项）", "",
             "| 核验项 | 文档声称 | 实际 | 结果 |", "|---|---|---|---|"]
    for it, c, a, r in rows:
        lines.append(f"| {it} | {c} | {a} | {r} |")
    if n_fail:
        lines += ["", "## 失败项", ""]
        for it, c, a, r in rows:
            if r == "FAIL":
                lines.append(f"- **{it}**：声称 {c}，实际 {a}")
    lines += ["", "---", "", "口径说明：",
              "- measurements.csv 每行一个性质值或明确标记的测量条件/计算值；是否可作目标由 sp_target_eligible 与 dedup_role 决定。",
              "- pending_unassigned.csv 保留原逐值挂账及本轮原文冲突；晶型/身份待补队列独立位于审计目录 follow_up_queue.csv。",
              "- 本轮原始89个结构/589条链接、改动前快照和来源指纹完整保留；不代表全库每条抽取值均已审核。"]
    with idem.atomic_text(os.path.join(D, "verification.md")) as f:
        f.write("\n".join(lines))
    print(f"{'✅ 全部通过' if n_fail == 0 else f'❌ {n_fail} 项不一致'} "
          f"({len(rows)-n_fail}/{len(rows)}) → collected/verification.md")
    for it, c, a, r in rows:
        if r == "FAIL":
            print(f"  FAIL: {it}: 声称={c} 实际={a}")


if __name__ == "__main__":
    main()
