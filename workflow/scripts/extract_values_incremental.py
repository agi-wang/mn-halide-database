#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_values_incremental.py — append newly parsed full texts to values_long.csv.

Why this exists: extract_values.py rebuilds values_long.csv from scratch and
re-numbers measurement_id from M000001.  After the LLM read-through those IDs
are the join key into 604 decision files, so a full rebuild would silently
invalidate every mapping.  This script only touches papers that have no rows
yet, keeps every existing row byte-identical, and continues the ID sequence.

Inputs : 02_extracted/pdf_text/*.txt, 02_extracted/values_long.csv
Output : 02_extracted/values_long.csv  (+ 02_extracted/values_incremental_log.json)

Usage: python scripts/extract_values_incremental.py [--dry-run] [--papers a,b]
"""
import argparse
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract_values as ev  # noqa: E402  (reuse the exact same patterns)
import idem  # noqa: E402

WS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '')
TXT_DIR = f"{WS}/02_extracted/pdf_text"
OUT = f"{WS}/02_extracted/values_long.csv"
LOG = f"{WS}/02_extracted/values_incremental_log.json"


def extract_one(txt_path):
    """Same regex sweep as extract_values.main(), for a single file."""
    base = os.path.basename(txt_path)[:-4] + ".pdf"
    txt = open(txt_path, errors="ignore").read()
    bounds = [0]
    for m in re.finditer("\f", txt):
        bounds.append(m.end())
    bounds.append(len(txt))

    def page_of(pos):
        lo, hi = 0, len(bounds) - 1
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if bounds[mid] <= pos:
                lo = mid
            else:
                hi = mid
        return lo + 1

    rows = []
    for prop, rx, unit_raw, unit_norm, kind in ev.COMPILED:
        for m in rx.finditer(txt):
            g = m.group(1)
            try:
                v = ev.norm_num(g)
            except Exception:
                continue
            ctx = txt[max(0, m.start() - 200): m.end() + 200]
            if prop.startswith("emission") and not (300 <= v <= 1200):
                continue
            if prop == "excitation_nm" and not (200 <= v <= 700):
                continue
            if prop == "absorption_nm" and not (200 <= v <= 1200):
                continue
            if prop == "plqy_pct" and not (0.05 <= v <= 100):
                continue
            if prop == "fwhm_nm" and not (5 <= v <= 500):
                continue
            if prop in ("dq_cm-1", "racah_B_cm-1") and not (100 <= v <= 50000):
                continue
            if prop == "bandgap_eV" and not (0.5 <= v <= 8):
                continue
            if prop == "lifetime" and not (0.01 <= v <= 1e9):
                continue
            u_raw = unit_raw or (m.group(2) if m.lastindex and m.lastindex >= 2 else "")
            v_norm, u_norm = v, unit_norm
            if prop == "lifetime" and u_raw:
                v_norm = v * ev.UNIT_TO_NS.get(u_raw, 1.0)
            if prop == "plqy_pct":
                v_norm = v / 100.0 if u_norm == "pct" else v
                u_norm = "fraction" if unit_norm == "pct" else unit_norm
            tf = ev.TF.search(ctx)
            assign = "unassigned"
            for arx, av in ev.ASSIGN_C:
                if arx.search(ctx):
                    assign = av
                    break
            tk = ev.TEMP_K.search(ctx)
            tc = ev.TEMP_C.search(ctx)
            rows.append(dict(
                pdf=base, property=("emission_nm" if prop == "emission_nm_rev" else prop),
                value_raw=v, unit_raw=(u_raw or ""), value_normalized=round(v_norm, 6),
                unit_normalized=u_norm, page=page_of(m.start()),
                table_figure=(f"{tf.group(1)} {tf.group(2)}" if tf else ""),
                temperature_K=(float(tk.group(1)) if tk else ""),
                temperature_C=(float(tc.group(1)) if tc else ""),
                emission_assignment=(assign if kind in ("emission", "excitation") else ""),
                context=" ".join(ctx.split())[:400], pos=m.start()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--papers", default="", help="comma separated sample ids to force")
    ap.add_argument("--force", action="store_true", help="忽略幂等状态强制重算")
    a = ap.parse_args()

    fp = idem.fingerprint(
        [f"{TXT_DIR}/*.txt", OUT],
        extra=[__file__, "v2", a.papers])
    if not a.force and not a.papers and idem.should_skip("extract_values_incremental", fp, [OUT]):
        print(f"[skip] values_long.csv 已覆盖全部 txt（指纹 {fp}）")
        return

    old = pd.read_csv(OUT)
    n_old = len(old)
    covered = {os.path.splitext(str(x))[0] for x in old["pdf"].unique()}
    print(f"既有 values_long: {n_old} 行 / {len(covered)} 篇", flush=True)

    txts = sorted(f"{TXT_DIR}/{f}" for f in os.listdir(TXT_DIR) if f.endswith(".txt"))
    replaced: set[str] = set()
    if a.papers:
        want = {x.strip() for x in a.papers.split(",") if x.strip()}
        todo = [t for t in txts if os.path.basename(t)[:-4] in want]
        # 幂等：--papers 重抽时先摘掉这些论文的旧行，避免重复追加
        stems = {os.path.basename(t)[:-4] for t in todo}
        mask = old["pdf"].astype(str).str.replace(r"\.pdf$", "", regex=True).isin(stems)
        if mask.any():
            replaced = set(old.loc[mask, "pdf"].astype(str))
            kept = old.loc[~mask].copy()
            print(f"--papers 重抽：摘除 {int(mask.sum())} 条旧行（{len(replaced)} 篇）", flush=True)
            old = kept
            n_old = len(old)
    else:
        todo = [t for t in txts if os.path.basename(t)[:-4] not in covered]
    print(f"待抽取: {len(todo)} 篇", flush=True)

    rows, per_paper = [], {}
    for k, t in enumerate(todo, 1):
        r = extract_one(t)
        if r:
            per_paper[os.path.basename(t)[:-4]] = len(r)
            rows.extend(r)
        if k % 20 == 0:
            print(f"  {k}/{len(todo)} 累计 {len(rows)} 值", flush=True)

    new = pd.DataFrame(rows)
    if new.empty:
        idem.mark_done("extract_values_incremental", fp, [OUT], note="0 新增")
        print("没有抽到新值（已登记状态，重跑将直接跳过）。")
        return
    new = new.drop_duplicates(subset=["pdf", "property", "value_raw", "page", "pos"])
    new = new.drop(columns=["pos"])
    new = new.sort_values(["pdf", "page", "property"]).reset_index(drop=True)
    start = n_old + 1
    new.insert(0, "measurement_id", [f"M{start + i:06d}" for i in range(len(new))])
    new = new[old.columns.tolist()]

    print(f"新增 {len(new)} 条，来自 {new.pdf.nunique()} 篇；ID 区间 M{start:06d}–M{start + len(new) - 1:06d}")
    print(new.property.value_counts().to_string())

    if a.dry_run:
        print("[dry-run] 未写盘")
        return

    out = pd.concat([old, new], ignore_index=True)
    idem.write_csv(out, OUT)
    log = {}
    if os.path.exists(LOG):
        log = json.load(open(LOG, encoding="utf-8"))
    log.setdefault("batches", []).append(dict(
        papers=len(todo), new_rows=int(len(new)),
        replaced_papers=sorted(replaced),
        id_range=[f"M{start:06d}", f"M{start + len(new) - 1:06d}"],
        per_paper=per_paper,
    ))
    idem.write_json(log, LOG)
    idem.mark_done("extract_values_incremental", fp, [OUT], note=f"+{len(new)} 行")
    print(f"写出 {OUT}: {len(out)} 行 × {len(out.columns)} 列")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
