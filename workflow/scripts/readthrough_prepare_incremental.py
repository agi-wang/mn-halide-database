#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""readthrough_prepare_incremental.py — 只为新入库的数值建精读包。

readthrough_prepare.py 会重建全部包并重排 P 编号，已有 604 包的 decisions
就全对不上了。本脚本只挑「measurements 里有值、但 sample 尚无包」的论文，
P 编号接着现有最大值往后排，manifest.csv 追加而不覆盖。

输出:
  pilot_readthrough/packages/P06xx_<slug>.json
  pilot_readthrough/packages/manifest.csv            (追加)
  pilot_readthrough/work_units_incremental.csv

用法: python scripts/readthrough_prepare_incremental.py [--dry-run]
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict

import pandas as pd

WS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '')
COL = f"{WS}/03_curated/collected"
OUT = f"{COL}/pilot_readthrough/packages"
RUN = f"{COL}/pilot_readthrough/batch_run"
TXT_DIR = f"{WS}/02_extracted/pdf_text"
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>,;)\]]{3,}")
BIG, MID = 40, 10


def slug(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    return s[:60] or "paper"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all", dest="all_papers", action="store_true",
                    help="也覆盖历史上从未进包的论文（默认只处理本批新值）")
    a = ap.parse_args()

    m = pd.read_csv(f"{COL}/measurements.csv", dtype=str, low_memory=False)
    vals = pd.read_csv(f"{WS}/02_extracted/values_long.csv")
    ctx = dict(zip(vals["measurement_id"].astype(str), vals["context"].fillna("")))
    mf_path = f"{OUT}/manifest.csv"
    exist = set(pd.read_csv(mf_path, keep_default_na=False)["sample_id"].astype(str))
    max_id = max(int(re.sub(r"\D", "", os.path.basename(p)[:5])) for p in glob.glob(f"{OUT}/P*.json"))
    st = pd.read_csv(f"{COL}/structures.csv", dtype=str, low_memory=False)
    st_by_doi = defaultdict(list)
    for r in st.itertuples():
        d = str(r.doi or "").strip().lower()
        if d:
            st_by_doi[d].append((str(r.structure_id), r.formula))

    todo = m[~m["sample_id"].isin(exist)]
    if not a.all_papers:
        # 默认只处理本批新抽值的论文（reviewer 标记），历史未精读的另跑 --all
        todo = todo[todo["reviewer"].fillna("") == "auto-extract-incremental"]
    print(f"measurements {len(m)} 行 | 已有包论文 {len(exist)} 篇 | 待建包 {todo.sample_id.nunique()} 篇 / {len(todo)} 值")
    if todo.empty:
        return

    pkgs, rows = [], []
    nid = max_id
    for sid, g in sorted(todo.groupby("sample_id"), key=lambda kv: -len(kv[1])):
        tp = f"{TXT_DIR}/{sid}.txt"
        if not os.path.exists(tp):
            rows.append(dict(pkg_id="", sample_id=sid, n_values=len(g), dup_of="",
                             bucket="", pkg="", status="no_text"))
            continue
        txt = open(tp, errors="ignore").read()
        dois = {d.lower().rstrip(".") for d in DOI_RE.findall(txt[:200000])}
        cand = []
        for d in dois:
            for cod, f in st_by_doi.get(d, []):
                if (cod, f) not in cand:
                    cand.append((cod, f))
        nid += 1
        pkg_id = f"P{nid:04d}"
        out = f"{OUT}/{pkg_id}_{slug(sid)}.json"
        n = len(g)
        payload = dict(
            pkg_id=pkg_id, sample_id=sid, txt_path=tp, txt_chars=len(txt),
            n_values=n, bucket=("big" if n >= BIG else ("mid" if n >= MID else "small")),
            out_assignments=f"{RUN}/{pkg_id}_{slug(sid)}_assignments.csv",
            out_compounds=f"{RUN}/{pkg_id}_{slug(sid)}_compounds.csv",
            hints=dict(doi_candidates=[{"structure_id": c, "formula": f} for c, f in cand[:30]],
                       link_tier="", link_cods=[], mn_screen_is_mn="", mn_screen_is_mnbr="",
                       source="incremental-2026-10-20"),
            values=[dict(measurement_id=r_["measurement_id"], property=r_["property"],
                         value_raw=r_["value_raw"], unit_raw=(r_["unit_raw"] or ""),
                         page=r_["page"], context=str(ctx.get(str(r_["measurement_id"]), ""))[:400])
                    for _, r_ in g.iterrows()],
        )
        if not a.dry_run:
            json.dump(payload, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        pkgs.append(payload)
        rows.append(dict(pkg_id=pkg_id, sample_id=sid, n_values=n, dup_of="",
                         bucket=payload["bucket"], pkg=out, status="pending"))

    print(f"新建包 {len(pkgs)} 个（P{max_id + 1:04d}–P{nid:04d}），共 {sum(p['n_values'] for p in pkgs)} 值")
    for p in pkgs:
        print(f"  {p['pkg_id']}  {p['n_values']:3d} 值  {p['bucket']:5s}  {p['sample_id']}")

    if a.dry_run:
        print("[dry-run] 未写盘")
        return

    mf = f"{OUT}/manifest.csv"
    old = pd.read_csv(mf, keep_default_na=False)
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(mf, index=False)
    print(f"manifest.csv 追加 {len(rows)} 行 → {len(old) + len(rows)} 行")

    caps = dict(big=4, mid=8, small=16)
    by = defaultdict(list)
    for p in pkgs:
        by[p["bucket"]].append(p["pkg_id"])
    units = []
    for b, ids in by.items():
        for k in range(0, len(ids), caps[b]):
            units.append((len(ids[k:k + caps[b]]),
                          sum(p["n_values"] for p in pkgs if p["pkg_id"] in ids[k:k + caps[b]]),
                          ids[k:k + caps[b]]))
    with open(f"{COL}/pilot_readthrough/work_units_incremental.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "n_papers", "n_values", "pkg_ids"])
        for k, (np_, nv, ids) in enumerate(units, 1):
            w.writerow([f"UI{k:03d}", np_, nv, ";".join(ids)])
    print(f"work_units_incremental.csv {len(units)} 个单元")
    for (np_, nv, ids) in units:
        print(f"  {np_} 篇 / {nv} 值: {';'.join(ids)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
