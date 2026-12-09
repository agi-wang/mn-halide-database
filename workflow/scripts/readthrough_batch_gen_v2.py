#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
readthrough_batch_gen.py — 精读批次产物标准生成器（SOP v1.0）

用法:
    python scripts/readthrough_batch_gen.py 03_curated/collected/pilot_readthrough_v2/decisions/batchN.json

决策 JSON 格式见 03_curated/collected/pilot_readthrough_v2/READING_SOP.md §6。
生成前自检（任一失败即中止、不写盘）:
  1. measurement_id 全量覆盖包内值, 不重不漏
  2. status/confidence 在受控词表
  3. assigned 行必备 evidence_quote/confidence/paper_compound/compound_formula
  4. evidence_quote 空白归一后是原文子串（逐字校验）
  5. property/value_raw/unit_raw/page 一律从包 JSON 带出, 决策不得携带
  6. assigned 行 formula 必须出现在同包 compounds 清单
  7. 有 assigned/multi_candidate 行的包必须有 compounds 清单
产物: batch_run/{pkg_id}_{slug}_assignments.csv + _compounds.csv
"""
import csv
import glob
import json
import os
import re
import sys

import os
WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = f"{WS}/03_curated/collected/pilot_readthrough_v2"
PKG = f"{BASE}/packages"
RUN = f"{BASE}/batch_run"

COLS = ["measurement_id", "property", "value_raw", "unit_raw", "page",
        "paper_compound", "compound_formula", "status", "confidence",
        "evidence_quote", "notes"]
CCOLS = ["paper", "compound_label", "formula", "ccdc_id",
         "in_library_structure_ids", "notes"]
STATUSES = {"assigned", "multi_candidate", "needs_page_check", "needs_si",
            "artifact", "out_of_scope", "unresolvable"}
CONF = {"high", "medium", "low"}


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def slug(sid):
    s = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", sid)
    s = re.sub(r"[^\w.\-]+", "_", s).strip("_")
    return s[:48]


def load_manifest():
    man = {}
    with open(f"{PKG}/manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            man[row["pkg_id"]] = row["sample_id"]
    return man


def main(decision_path):
    with open(decision_path, encoding="utf-8") as f:
        D = json.load(f)
    man = load_manifest()
    errors = []
    plan = []  # (pid, sid, a_rows, c_rows)

    for pid, pkg_dec in D["packages"].items():
        jf = glob.glob(f"{PKG}/{pid}_*.json")
        if not jf:
            errors.append(f"{pid}: 包 JSON 不存在")
            continue
        with open(jf[0], encoding="utf-8") as f:
            p = json.load(f)
        with open(p["txt_path"], encoding="utf-8", errors="ignore") as f:
            txt = norm(f.read())
        want = {v["v2_id"]: v for v in p["values"]}
        rows = pkg_dec.get("rows", [])

        # 1) 覆盖性
        got = [r["measurement_id"] for r in rows]
        miss = set(want) - set(got)
        extra = set(got) - set(want)
        if miss:
            errors.append(f"{pid}: 缺 measurement_id {sorted(miss)}")
        if extra:
            errors.append(f"{pid}: 多 measurement_id {sorted(extra)}")
        if len(got) != len(set(got)):
            errors.append(f"{pid}: measurement_id 重复")

        a_rows = []
        for r in rows:
            mid = r.get("measurement_id", "?")
            if mid not in want:
                continue
            v = want[mid]
            st = r.get("status", "")
            cf = r.get("confidence", "")
            q = norm(r.get("evidence_quote", ""))
            tag = f"{pid}/{mid}"

            # 2) 受控词表
            if st not in STATUSES:
                errors.append(f"{tag}: 非法 status '{st}'")
            # 3) assigned 必备字段
            if st == "assigned":
                if cf not in CONF:
                    errors.append(f"{tag}: assigned 行 confidence 必须 high/medium/low")
                if not q:
                    errors.append(f"{tag}: assigned 行缺 evidence_quote")
                if not r.get("paper_compound"):
                    errors.append(f"{tag}: assigned 行缺 paper_compound")
                if not r.get("compound_formula"):
                    errors.append(f"{tag}: assigned 行缺 compound_formula")
            elif cf and cf not in CONF:
                errors.append(f"{tag}: 非法 confidence '{cf}'")
            # 4) quote 逐字
            if q and q not in txt:
                errors.append(f"{tag}: evidence_quote 未命中原文: '{q[:60]}...'")
            # 5) 防呆: 决策不得携带包内字段
            for k in ("property", "value_raw", "unit_raw", "page"):
                if k in r and str(r[k]) != str(v.get(k, "")):
                    errors.append(f"{tag}: 决策携带 {k} 与包不一致(该列由生成器带出, 请删除)")
            a_rows.append([mid, v["property"], v["value_raw"], v["unit_raw"],
                           v["page"], r.get("paper_compound", ""),
                           r.get("compound_formula", ""), st, cf,
                           r.get("evidence_quote", ""), r.get("notes", "")])

        # 6) compounds 清单
        comps = pkg_dec.get("compounds", [])
        has_asg = any(r.get("status") in ("assigned", "multi_candidate")
                      for r in rows)
        if has_asg and not comps:
            errors.append(f"{pid}: 有 assigned/multi 行但缺 compounds 清单")
        formulas = {c.get("formula", "") for c in comps}
        for r in rows:
            if r.get("status") == "assigned" and r.get("compound_formula") \
                    and r["compound_formula"] not in formulas:
                errors.append(
                    f"{pid}/{r['measurement_id']}: formula '{r['compound_formula']}' "
                    f"不在 compounds 清单")
        for c in comps:
            if not c.get("compound_label") or not c.get("formula"):
                errors.append(f"{pid}: compounds 行缺 label/formula: {c}")
        c_rows = [[man.get(pid, p["sample_id"]), c.get("compound_label", ""),
                   c.get("formula", ""), c.get("ccdc_id", ""),
                   c.get("in_library_structure_ids", ""),
                   c.get("notes", "")] for c in comps]
        plan.append((pid, man.get(pid, p["sample_id"]), a_rows, c_rows))

    if errors:
        print(f"自检失败 {len(errors)} 处, 未写盘。修正决策后重跑:\n")
        for e in errors:
            print("  ✗", e)
        sys.exit(1)

    for pid, sid, a_rows, c_rows in plan:
        if not a_rows:
            continue
        s = slug(sid)
        fa = f"{RUN}/{pid}_{s}_assignments.csv"
        with open(fa, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            w.writerows(a_rows)
        if c_rows:
            fc = f"{RUN}/{pid}_{s}_compounds.csv"
            with open(fc, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(CCOLS)
                w.writerows(c_rows)
        st_dist = {}
        for r in a_rows:
            st_dist[r[7]] = st_dist.get(r[7], 0) + 1
        print(f"  ✓ {pid} {len(a_rows)} 行 {st_dist} -> {os.path.basename(fa)}")
    print(f"\n生成完成: {len(plan)} 包。下一步跑机检: "
          f"python scripts/readthrough_merge.py")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
