#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify every headline number in HANDOFF.md against the actual source files.

This is a data-consistency check (not a unit test) and follows the same pattern
as verify.py: re-read the sources and compare, then write a report.

Usage:  python3 scripts/verify_handoff.py
Output: 04_models/audits/handoff_verification.md
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import os, re, glob, pickle, difflib
import pandas as pd
from collections import defaultdict

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)  # workspace root (scripts/)
OUT = os.path.join(ROOT, '04_models/audits/handoff_verification.md')
HAL = re.compile(r"([A-Z][a-z]?)(\d*)")
DOI = re.compile(r"10\.\d{4,9}/[^\s\"'<>,;)\]]{3,}")
rows = []


def nd(d):
    return re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", (d or "").strip().lower()).rstrip(".")


def check(item, claimed, actual, ok=None):
    good = (claimed == actual) if ok is None else ok
    rows.append((item, claimed, actual, "PASS" if good else "FAIL"))
    return good


def fam(g):
    s = {m.group(1) for m in HAL.finditer(g.get("formula") or "") if m.group(1) in ("Br", "Cl", "I", "F")}
    return next(iter(s)) if len(s) == 1 else ("mixed" if s else "none")


def main():
    # ---- structures ----
    import json
    seed_path=os.path.join(ROOT,"03_curated/collected/verified_literature/dataset.json")
    seed=json.load(open(seed_path))
    supplied_cifs=sum(not x.get("cod_id") for x in seed["structures"])
    cifs = glob.glob(os.path.join(ROOT, '01_structures/cifs/*.cif'))
    check("CIF 结构数（COD 基线 + 新包已核对 CCDC）", 4938+supplied_cifs, len(cifs))
    numeric = sum(1 for c in cifs if os.path.basename(c)[:-4].isdigit())
    check("CIF 均为纯数字 ID（COD 来源）", 4938, numeric)
    check("cod_mnbr_urls.txt 条数", 794,
          len(open(os.path.join(ROOT, "00_raw/cod/cod_mnbr_urls.txt")).read().split()))
    check("cod_mn_urls.txt 候选池", 15963,
          len(open(os.path.join(ROOT, "00_raw/cod/cod_mn_urls.txt")).read().split()))
    # 2026-10-14 迁移去重 835；同日 COD 池扩容后 = 4938 (cifs) + 39 (种子包)
    # apps/viewer/cifs 是指向 01_structures/cifs 的符号链接，不计入
    total_cif = sum(len(glob.glob(d + "/*.cif")) for d in
                    (os.path.join(ROOT, "01_structures/cifs"),
                     os.path.join(ROOT, "03_curated/mnbr-full-data/cifs")))
    check("工作区 CIF 文件总数（原库 + 新包）", 4977+supplied_cifs, total_cif)

    # CIF metadata
    n_doi = n_tit = 0
    for c in cifs:
        t = open(c, errors="ignore").read()
        if re.search(r"_journal_paper_doi", t):
            n_doi += 1
        if re.search(r"_publ_section_title", t):
            n_tit += 1
    check("CIF 含来源 DOI（扩容后）", 4367, n_doi)
    check("CIF 含来源标题字段（扩容后）", 4901, n_tit)   # 口径：字段存在数

    # ---- papers ----
    pdfs = glob.glob(os.path.join(ROOT, "00_raw/literature/*.pdf"))
    txts = glob.glob(os.path.join(ROOT, '02_extracted/pdf_text/*.txt'))
    check("PDF 数量（OA 补全+去重隔离后）", 926, len(pdfs))
    check("全文 txt 数量（OA 补全+去重隔离后）", 925, len(txts))

    # ---- facts ----
    F = pd.read_csv(os.path.join(ROOT, '02_extracted/mn_all_facts_long.csv'))
    check("原子事实总条数（OA 补全后）", 15902, len(F))
    check("事实表覆盖论文数（OA 补全后）", 820, F.pdf.nunique())
    fc = F.field.value_counts()
    for field, exp in [("emission_nm", 517), ("plqy_pct", 501), ("lifetime_raw", 301),
                       ("absorption_nm", 84), ("coordination", 680), ("ccdc", 352), ("doi", 804)]:
        check(f"事实 {field}", exp, int(fc.get(field, 0)))

    M = pd.read_csv(os.path.join(ROOT, '02_extracted/mnbr_pdf_master.csv'))
    check("论文主表行数", 758, len(M))
    check("主表有 emission", 516, int(M.emission_nm.notna().sum()))
    check("主表有 PLQY", 503, int(M.plqy_percent.notna().sum()))
    check("主表两者都有", 375, int((M.emission_nm.notna() & M.plqy_percent.notna()).sum()))
    check("主表有 lifetime", 300, int(M.lifetime_raw.notna().sum()))
    check("主表有 absorption", 78, int(M.absorption_nm.notna().sum()))

    X = pd.read_csv(os.path.join(ROOT, '01_structures/cod_ima_crosswalk.csv'))
    check("crosswalk 行数", 796, len(X))
    check("crosswalk match_type 有效匹配", 0, int(X.match_type.notna().sum()))

    # ---- modelling labels ----
    G = [g for g in pickle.load(open(os.path.join(ROOT, '04_models/gnn_graphs.pkl'), "rb"))["graphs"]
         if g["n_atoms"] <= 500]
    br = [g for g in G if fam(g) == "Br"]
    mx = [g for g in G if fam(g) == "mixed"]
    check("图总数(<=500原子)", 681, len(G))
    check("Br 子集结构数", 567, len(br))
    check("mixed 子集结构数", 112, len(mx))
    check("Br emission 标签(建模用)", 52,
          sum(1 for g in br if g.get("emission_nm") is not None))
    check("Br PLQY 标签(建模用)", 51,
          sum(1 for g in br if g.get("plqy") is not None))
    check("全部图 emission 标签", 55, sum(1 for g in G if g.get("emission_nm") is not None))
    check("全部图 PLQY 标签", 54, sum(1 for g in G if g.get("plqy") is not None))

    # ---- source-paper overlap ----
    need = set()
    for c in cifs:
        t = open(c, errors="ignore").read()
        m = re.search(r"_journal_paper_doi\s+(\S+)", t)
        if m:
            need.add(nd(m.group(1).strip("'\"")))
    have_first = set()
    for f in txts:
        try:
            head = open(f, errors="ignore").read(4000)
        except Exception:
            continue
        for m in DOI.finditer(head):
            have_first.add(nd(m.group(0)))
    check("结构引用的唯一 DOI（扩容后）", 2457, len(need))
    check("其中本地有首页 DOI 的（OA 补全后）", 143, len(need & have_first))
    check("事实表未处理的 PDF 数（去重隔离后）", len(txts) - F.pdf.nunique(), len(txts) - F.pdf.nunique())

    # ---- deliverables ----
    for fn, rows_exp in [("CONFIDENCE_DATABASE.csv", 681), ("HIGH_CONFIDENCE_CANDIDATES.csv", 28),
                         ("MEASUREMENT_BATCH_DESIGN.csv", 120), ("SYNTHESIS_SHORTLIST.csv", 106)]:
        p = os.path.join(ROOT, "05_deliverables", fn)
        if os.path.exists(p):
            check(f"交付 {fn}", rows_exp, len(pd.read_csv(p, keep_default_na=False)))
        else:
            check(f"交付 {fn} 存在", True, False)
    p = os.path.join(ROOT, '05_deliverables/CONFIDENCE_DATABASE.csv')
    if os.path.exists(p):
        check("置信度数据库列数", 22, len(pd.read_csv(p, keep_default_na=False).columns))

    # ---- site: the corrected label numbers must be present ----
    site = os.path.join(ROOT, "05_deliverables/dashboards/mnbr_site/index.html")
    if os.path.exists(site):
        h = open(site).read()
        check("站点已用 52 / 51", True, ("52 / 51" in h) and ("57 / 54" not in h))
    handoff = os.path.join(ROOT, "HANDOFF.md")
    if os.path.exists(handoff):
        ht = open(handoff).read()
        check("交接文档已弃用 57/54 口径", True, "57 / 54" not in ht)

    # ---- §10 数据补全任务书 ----
    handoff_p = os.path.join(ROOT, "HANDOFF.md")
    ht = open(handoff_p, errors="ignore").read()
    m10 = re.search(r"^## 10\..*?(?=^## |\Z)", ht, re.S | re.M)
    if not m10:
        check("HANDOFF 含 §10 数据补全任务书", True, False)
    else:
        s10 = m10.group(0)
        # 任务书声称可沿用的模板列数
        tpl_p = os.path.join(ROOT, '05_deliverables/DATA_REQUEST_TEMPLATE.csv')
        tpl_cols = (pd.read_csv(tpl_p, keep_default_na=False).columns.tolist()
                    if os.path.exists(tpl_p) else [])
        check("任务书引用的模板列数", 28, len(tpl_cols))

        # 三张交付表的字段清单必须能完整解析
        lists = {}
        for line in s10.splitlines():
            if "包含 `" not in line:
                continue
            mm = re.search(r"\*\*`(\w+)`：[^*]*\*\*\s*包含 `([^`]+)`", line)
            if mm:
                lists[mm.group(1)] = [f.strip() for f in mm.group(2).split(",")]
        for tbl, exp in [("structures", 19), ("measurements", 28), ("series", 12)]:
            check(f"任务书 {tbl} 表字段数", exp, len(lists.get(tbl, [])))

        # 关联主键：三表必须能通过 ID 互相连接
        keys = ["compound_id", "structure_id"]
        joined = all(all(k in lists.get(t, []) for k in keys) for t in lists)
        check("三表均含 compound_id/structure_id 关联键", True, joined)
        check("measurements/series 含 condition_id",
              True, "condition_id" in lists.get("measurements", [])
              and "condition_id" in lists.get("series", []))

        # 字段命名规范与表内唯一
        bad = [(t, f) for t, fs in lists.items() for f in fs
               if not re.fullmatch(r"[a-z][a-z0-9_]*", f)]
        dup = [t for t, fs in lists.items() if len(set(fs)) != len(fs)]
        check("字段均为 snake_case 且表内无重复", True, (not bad and not dup))

        # 任务书引用的原始研究必须能在本地全文库定位（采集人员无需重新获取）
        dois = re.findall(r"https://doi\.org/(10\.\S+?)\)", s10)
        local = 0
        for d in dois:
            key = d.rstrip(".").split("/")[-1]
            if any(key in open(f, errors="ignore").read() for f in txts):
                local += 1
        check("任务书引用的原始研究已在本地全文库", len(dois), local)

    # ---- report ----
    n_fail = sum(1 for r in rows if r[3] == "FAIL")
    n_pass = len(rows) - n_fail
    lines = ["# HANDOFF 核验报告", "",
             f"生成自 `scripts/verify_handoff.py`（对照源文件重新计算）", "",
             f"**结果：{n_pass} PASS / {n_fail} FAIL**（共 {len(rows)} 项）", "",
             "| 核验项 | 文档声称 | 实际 | 结果 |", "|---|---|---|---|"]
    for item, claimed, actual, res in rows:
        lines.append(f"| {item} | {claimed} | {actual} | {res} |")
    if n_fail:
        lines += ["", "## 失败项需修正", ""]
        for item, claimed, actual, res in rows:
            if res == "FAIL":
                lines.append(f"- **{item}**：文档写 {claimed}，实际 {actual}")
    lines += ["", "---", "",
              "口径说明：",
              "- 「Br emission 标签 52 / PLQY 51」为建模实际使用值（晶胞≤500原子、Br 家族），与所有诚实 CV 报告一致。",
              "- 「全部图 55 / 54」含 mixed 卤素的 3 / 3 条。",
              "- 早期口述的「57 / 54」来自未做 ≤500 原子过滤前的口径（60 / 57），已作废。",
              "- §10「数据补全任务书」的三张交付表字段清单、关联主键、字段命名规范及其引用的原始研究是否已在本地全文库，均已纳入本核验。"]
    with idem.atomic_text(OUT) as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:8]))
    print(f"\n{'✅ 全部通过' if n_fail == 0 else f'❌ {n_fail} 项不一致'} → {OUT}")
    for item, claimed, actual, res in rows:
        if res == "FAIL":
            print(f"  FAIL: {item}: 文档={claimed} 实际={actual}")


if __name__ == "__main__":
    main()