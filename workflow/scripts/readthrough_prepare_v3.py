#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""readthrough_prepare_v3.py — v3 增量键值精读包生成器。

输入 : 02_extracted/values_long_v3_extra.csv  (extract_values_v2.py 产物)
       02_extracted/values_long.csv     (v1, 仅用于 prior-decision 提示)
       03_curated/collected/measurements.csv (v1 裁决状态提示)
       02_extracted/pdf_text/*.txt

输出 : 03_curated/collected/pilot_readthrough_v3/packages/
         manifest.csv / work_units.csv / P*.json

与 v1 的差异:
  - 覆盖 v2 全部数值（不只挂账），每行带 v2_id 与 v2_flag；
  - 每条值附 v1_hint：可匹配到的旧 measurement_id + 旧裁决状态
    （assigned/artifact/out_of_scope/…），仅作参考，不构成结论；
  - 路径可移植（不再硬编码 Windows 根）。

用法: python3 scripts/readthrough_prepare_v2.py
"""
import csv
import glob
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict

import pandas as pd

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(WS, "02_extracted", "values_long_v3_extra.csv")
V1 = os.path.join(WS, "02_extracted", "values_long.csv")
MEAS = os.path.join(WS, "03_curated", "collected", "measurements.csv")
TXT_DIR = os.path.join(WS, "02_extracted", "pdf_text")
OUT = os.path.join(WS, "03_curated", "collected", "pilot_readthrough_v3", "packages")

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>,;)\]]{3,}")
BIG, MID = 40, 10


def slug(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    return s[:60] or "paper"


def norm_txt(s):
    return re.sub(r"\s+", " ", s)


def build_v1_hint():
    """(pdf, property, value_raw) -> list of (page, measurement_id, status)."""
    if not (os.path.exists(V1) and os.path.exists(MEAS)):
        return {}
    v1 = pd.read_csv(V1, keep_default_na=False, low_memory=False)
    meas = pd.read_csv(MEAS, keep_default_na=False, low_memory=False,
                       usecols=["measurement_id", "value_status", "link_status"])
    st = dict(zip(meas.measurement_id, meas.value_status))
    lk = dict(zip(meas.measurement_id, meas.link_status))
    hint = defaultdict(list)
    for r in v1.itertuples():
        mid = str(r.measurement_id)
        hint[(r.pdf, r.property, str(r.value_raw))].append(
            (int(r.page or 0), mid, st.get(mid, ""), lk.get(mid, "")))
    return hint


def main():
    os.makedirs(OUT, exist_ok=True)
    V = pd.read_csv(V2, keep_default_na=False, low_memory=False)
    V["sample_id"] = V["pdf"].str.replace(r"\.pdf$", "", regex=True)
    hint_map = build_v1_hint()

    papers = defaultdict(list)
    for r in V.itertuples():
        papers[r.sample_id].append(r)

    seen_hash, dup_of, txt_cache = {}, {}, {}
    for sid in papers:
        p = os.path.join(TXT_DIR, sid + ".txt")
        if not os.path.exists(p):
            dup_of[sid] = "NO_TXT"
            continue
        t = open(p, errors="ignore").read()
        txt_cache[sid] = t
        h = hashlib.md5(norm_txt(t[:6000]).encode()).hexdigest()
        if h in seen_hash:
            dup_of[sid] = seen_hash[h]
        else:
            seen_hash[h] = sid

    rows, pkgs = [], []
    for sid, vals in sorted(papers.items(), key=lambda kv: -len(kv[1])):
        if sid in dup_of:
            rows.append(dict(pkg_id="", sample_id=sid, n_values=len(vals),
                             dup_of=dup_of[sid], bucket="", pkg="",
                             status="duplicate" if dup_of[sid] != "NO_TXT"
                             else "no_text"))
            continue
        t = txt_cache[sid]
        dois = {d.lower().rstrip(".").lower()
                for d in DOI_RE.findall(t[:200000])}
        i = len(pkgs) + 1
        pkg_id = f"P{i:04d}"
        slugf = slug(sid)
        out = f"{OUT}/{pkg_id}_{slugf}.json"
        n = len(vals)
        bucket = "big" if n >= BIG else ("mid" if n >= MID else "small")

        values = []
        for v in vals:
            cands = hint_map.get(
                (v.pdf, v.property, str(v.value_raw)), [])
            # prefer same page, else first candidate
            same = [c for c in cands if c[0] == int(v.page or 0)]
            pick = (same or cands or [None])[0]
            values.append(dict(
                v3_id=v.v3_id, property=v.property,
                value_raw=v.value_raw, unit_raw=v.unit_raw,
                value_normalized=v.value_normalized,
                unit_normalized=v.unit_normalized,
                page=v.page, table_figure=v.table_figure,
                temperature_K=v.temperature_K,
                temperature_C=v.temperature_C,
                lambda_ex_nm=getattr(v, "lambda_ex_nm", ""),
                phase_hint=getattr(v, "phase_hint", ""),
                v2_flag=v.v2_flag, context=v.context,
                v1_hint=(dict(measurement_id=pick[1], v1_page=pick[0],
                              v1_status=pick[2], v1_link=pick[3])
                         if pick else None)))

        payload = dict(
            pkg_id=pkg_id, sample_id=sid,
            txt_path=os.path.join(TXT_DIR, sid + ".txt"), txt_chars=len(t),
            n_values=n, bucket=bucket,
            doi_candidates=sorted(dois)[:30],
            out_assignments=os.path.join(
                os.path.dirname(OUT), "batch_run",
                f"{pkg_id}_{slugf}_assignments.csv"),
            values=values)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        pkgs.append(payload)
        rows.append(dict(pkg_id=pkg_id, sample_id=sid, n_values=n,
                         dup_of="", bucket=bucket, pkg=out, status="pending"))

    # remove stale package JSONs from earlier runs (manifest is the truth)
    valid_json = {os.path.basename(r["pkg"]) for r in rows}
    for old in glob.glob(os.path.join(OUT, "P*.json")):
        if os.path.basename(old) not in valid_json:
            os.remove(old)

    with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    caps = dict(big=4, mid=8, small=16)
    by_bucket = defaultdict(list)
    for p in pkgs:
        by_bucket[p["bucket"]].append(p["pkg_id"])
    units = []
    for b, ids in by_bucket.items():
        for k in range(0, len(ids), caps[b]):
            units.append(ids[k:k + caps[b]])
    with open(os.path.join(OUT, "work_units.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "n_papers", "n_values", "pkg_ids"])
        for k, u in enumerate(units, 1):
            nvs = sum(p["n_values"] for p in pkgs if p["pkg_id"] in u)
            w.writerow([f"U{k:03d}", len(u), nvs, ";".join(u)])

    n_dup = sum(1 for r in rows if r["status"] == "duplicate")
    n_notxt = sum(1 for r in rows if r["status"] == "no_text")
    print(f"论文: {len(papers)} 篇 | 查重合并: {n_dup} | 无全文: {n_notxt} | "
          f"唯一待读: {len(pkgs)}")
    print(f"v2 数值: {len(V)} 条")
    print(f"工作单元: {len(units)} 个")
    print(f"输出: {OUT}/")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
