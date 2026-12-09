#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ingest_measurements_incremental.py — 把新抽到的数值追加进 §10 交付表。

与 collect_task10.py 的全量重建互补：本脚本只追加 values_long.csv 里
measurement_id 尚未出现在 measurements.csv 的行，已有 11,890 行原样保留
（它们的 compound_id / rt_* 是 604 包精读的产物，不能被重算覆盖）。

新行按 §10 字段表补齐 35 列，状态一律 ambiguous，等第 4 步精读再定。

用法: python scripts/ingest_measurements_incremental.py [--dry-run]
"""
import argparse
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idem

WS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '')
COL = f"{WS}/03_curated/collected"
VALS = f"{WS}/02_extracted/values_long.csv"
MEAS = f"{COL}/measurements.csv"


PEND = f"{COL}/pending_unassigned.csv"


def sync_pending(out: pd.DataFrame) -> None:
    """把「未定且未进精读」的值补进 pending 队列，保持两张表口径一致。

    幂等：只补 measurement_id 尚不在 pending 里的行，重跑为空操作。
    """
    need_cols = ["measurement_id", "sample_id", "property", "value_raw",
                 "unit_raw", "page", "context"]
    if os.path.exists(PEND):
        pend = pd.read_csv(PEND, dtype=str, low_memory=False)
    else:
        pend = pd.DataFrame(columns=need_cols)
    have = set(pend["measurement_id"].astype(str))
    cand = out[(out["value_status"].astype(str) == "ambiguous")]
    if "rt_status" in out.columns:
        rt = cand["rt_status"].fillna("").astype(str).str.strip()
        cand = cand[rt.isin(["", "nan", "None"])]
    add = cand[~cand["measurement_id"].astype(str).isin(have)]
    if add.empty:
        print(f"pending_unassigned.csv 无需变更（{len(pend)} 行）")
        return
    for c in need_cols:
        if c not in add.columns:
            add[c] = ""
    merged = pd.concat([pend, add[need_cols].astype(str)], ignore_index=True)
    idem.write_csv(merged, PEND)
    print(f"pending_unassigned.csv +{len(add)} → {len(merged)} 行")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    v = pd.read_csv(VALS)
    m = pd.read_csv(MEAS, dtype={"structure_id": str, "compound_id": str}, low_memory=False)
    have = set(m["measurement_id"].astype(str))
    new = v[~v["measurement_id"].astype(str).isin(have)].copy()
    print(f"values_long {len(v)} 行 | measurements {len(m)} 行 | 待入库 {len(new)} 行")
    if new.empty:
        if not a.dry_run:
            sync_pending(m)
        return

    new["sample_id"] = new["pdf"].str.replace(".pdf", "", regex=False)
    new["condition_id"] = new.apply(
        lambda r: f"{r.sample_id}|p{r.page}|T{r.temperature_K if pd.notna(r.temperature_K) else (r.temperature_C if pd.notna(r.temperature_C) else 'NA')}",
        axis=1)
    new["band_id"] = new["measurement_id"]
    new["source_file"] = "00_raw/literature/" + new["pdf"]
    new["temperature_value"] = new["temperature_K"].where(new["temperature_K"].notna(), new["temperature_C"])
    new["temperature_unit"] = new.apply(
        lambda r: "K" if pd.notna(r["temperature_K"]) else ("C" if pd.notna(r["temperature_C"]) else ""),
        axis=1)
    new["page_table_figure"] = new["table_figure"].fillna("")
    new["notes"] = new.apply(
        lambda r: f"assign=none/none; ctx: {str(r.context)[:180]}", axis=1)
    new["value_status"] = "ambiguous"
    new["reviewer"] = "auto-extract-incremental"

    cols = m.columns.tolist()
    for c in cols:
        if c not in new.columns:
            new[c] = ""
    out = pd.concat([m, new[cols]], ignore_index=True)

    print("新增值性质分布:")
    print(new["property"].value_counts().to_string())
    print(f"合并后 {len(out)} 行 × {len(out.columns)} 列")
    if a.dry_run:
        print("[dry-run] 未写盘")
        return
    idem.write_csv(out, MEAS)
    print(f"写出 {MEAS}")

    sync_pending(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
