#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_values.py — value extraction with page, units and provenance.

Every optical/structural value mentioned in the 877 local fulltexts becomes
one row carrying: raw value + unit, normalised value + unit, the page it sits
on, the table/figure it is attributed to, and a context snippet used as
evidence.  This is the measurement-level input for the §10 delivery tables.
"""
import os, re, glob, json
from collections import defaultdict
import argparse
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = ROOT
WORK = os.path.join(WS, "scripts")
TXT = sorted(glob.glob(os.path.join(WS, "02_extracted/pdf_text") + "/*.txt"))
OUT = os.path.join(WS, "02_extracted/values_long.csv")

NUM = r"(\d{1,5}(?:[.,]\d+)?)"

PATS = [
    # (property, regex, unit_raw, normaliser, assignment keywords)
    ("emission_nm",
     r"(?:emission|emitting|emits|photoluminesc\w*|luminesc\w*|PL)\s*(?:peak|maximum|max\.?|band|centered|center|at|of|is|are|was|were|shows?|exhibit\w*|located)?[^.]{0,70}?"
     + NUM + r"\s*nm", "nm", "nm", "emission"),
    ("emission_nm_rev",
     NUM + r"\s*nm\D{0,30}?(?:emission|emitting|emission peak)", "nm", "nm", "emission"),
    ("excitation_nm",
     r"(?:excitation|excited at|excited with|λex|lex|upon excitation at|monitored at|detected at)"
     r"[^.]{0,50}?" + NUM + r"\s*nm", "nm", "nm", "excitation"),
    ("plqy_pct",
     r"(?:PLQY|photoluminesc\w*\s+quantum yield|quantum yield|Φ\s*PL|internal quantum yield|IQE)"
     r"[^.]{0,45}?" + NUM + r"\s*%", "%", "pct", "plqy"),
    ("lifetime",
     r"(?:lifetime|decay time|τ|tau)\s*(?:of|is|are|was|were|=|:)?[^.]{0,40}?"
     + NUM + r"\s*(ns|μs|µs|us|ms|s)\b", None, "ns", "lifetime"),
    ("absorption_nm",
     r"(?:absorption|absorbance|abs\.|diffuse reflectance|band at|shoulder at)"
     r"[^.]{0,50}?" + NUM + r"\s*nm", "nm", "nm", "absorption"),
    ("fwhm_nm",
     r"(?:FWHM|full width at half[\s-]maximum|half[\s-]width)[^.]{0,40}?" + NUM + r"\s*nm",
     "nm", "nm", "fwhm"),
    ("dq_cm-1",
     r"(?:10\s*Dq|Dq|crystal[\s-]field splitting|ligand[\s-]field strength)"
     r"[^.]{0,45}?" + NUM + r"\s*cm[-–−]?1", "cm-1", "cm-1", "dq"),
    ("racah_B_cm-1",
     r"(?:Racah\s*B|B\s*parameter|nephelauxetic)[^.]{0,45}?" + NUM + r"\s*cm[-–−]?1",
     "cm-1", "cm-1", "racah"),
    ("bandgap_eV",
     r"(?:band\s*gap|bandgap|Eg|optical gap)[^.]{0,40}?" + NUM + r"\s*eV", "eV", "eV", "bandgap"),
]
COMPILED = [(p, re.compile(rx, re.I), u, n, a) for p, rx, u, n, a in PATS]

ASSIGN = [
    (r"charge[\s-]transfer|\bCT\b|ligand[\s-]to[\s-]metal|MLCT|LMCT", "charge_transfer"),
    (r"ligand[\s-]cent(?:er|red)|ligand emission|π\s*[-→]\s*π\*|intraligand", "ligand_centred"),
    (r"d[\s-]*[-–]\s*d|4T1|4T2|d–d transition|spin[\s-]forbidden", "Mn_d-d"),
    (r"self[\s-]trapped exciton|\bSTE\b", "STE"),
    (r"defect|impurity|vacancy", "defect"),
]
ASSIGN_C = [(re.compile(r, re.I), v) for r, v in ASSIGN]

TF = re.compile(r"\b(Table|Tab\.|Figure|Fig\.|Scheme|Chart|Page|p\.)\s*(\d{1,3})\b", re.I)
TEMP_K = re.compile(r"\b(\d{2,3})\s*K\b")
TEMP_C = re.compile(r"\b(\d{2,3})\s*°?\s*C\b")

UNIT_TO_NS = {"ns": 1.0, "μs": 1e3, "µs": 1e3, "us": 1e3, "ms": 1e6, "s": 1e9}


def norm_num(s):
    return float(str(s).replace(",", "."))


def main():
    ap = argparse.ArgumentParser(description="全量重建 values_long.csv（会重新编号，默认拒绝执行）")
    ap.add_argument("--force-renumber", action="store_true",
                    help="确认要全量重建并重新编号 M000001 起（会使精读包失联）")
    ap.add_argument("--force", action="store_true", help="忽略幂等状态强制重算")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    # 幂等门 1：存在精读包时，全量重建会重新编号 → 默认拒绝
    if not idem.guard_dependents(
            "extract_values.py 会从 M000001 重新编号 values_long.csv", a.force_renumber):
        raise SystemExit(2)

    # 幂等门 2：输入未变且产物就绪 → 直接跳过
    fp = idem.fingerprint(TXT, extra=[__file__, "v2"])
    if not a.force and idem.should_skip("extract_values", fp, [OUT]):
        print(f"[skip] values_long.csv 已是最新（指纹 {fp}）；如需重算加 --force")
        return

    rows = []
    for t in TXT:
        base = os.path.basename(t)[:-4] + ".pdf"
        txt = open(t, errors="ignore").read()
        # page boundaries from pdftotext form feeds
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

        for prop, rx, unit_raw, unit_norm, kind in COMPILED:
            for m in rx.finditer(txt):
                g = m.group(1)
                try:
                    v = norm_num(g)
                except Exception:
                    continue
                ctx = txt[max(0, m.start() - 200): m.end() + 200]
                # sanity ranges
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
                v_norm = v
                u_norm = unit_norm
                if prop == "lifetime" and u_raw:
                    v_norm = v * UNIT_TO_NS.get(u_raw, 1.0)
                if prop == "plqy_pct":
                    v_norm = v / 100.0 if u_norm == "pct" else v
                    u_norm = "fraction" if unit_norm == "pct" else unit_norm
                tf = TF.search(ctx)
                assign = "unassigned"
                for arx, av in ASSIGN_C:
                    if arx.search(ctx):
                        assign = av
                        break
                tk = TEMP_K.search(ctx)
                tc = TEMP_C.search(ctx)
                rows.append(dict(
                    pdf=base, property=("emission_nm" if prop == "emission_nm_rev" else prop),
                    value_raw=v, unit_raw=(u_raw or ""), value_normalized=round(v_norm, 6),
                    unit_normalized=u_norm, page=page_of(m.start()),
                    table_figure=(f"{tf.group(1)} {tf.group(2)}" if tf else ""),
                    temperature_K=(float(tk.group(1)) if tk else ""),
                    temperature_C=(float(tc.group(1)) if tc else ""),
                    emission_assignment=(assign if kind in ("emission", "excitation") else ""),
                    context=" ".join(ctx.split())[:400], pos=m.start()))

    D = pd.DataFrame(rows)
    D = D.drop_duplicates(subset=["pdf", "property", "value_raw", "page", "pos"])
    D = D.drop(columns=["pos"])
    D = D.sort_values(["pdf", "page", "property"]).reset_index(drop=True)
    D.insert(0, "measurement_id", [f"M{i+1:06d}" for i in range(len(D))])
    if a.dry_run:
        print(f"[dry-run] 会写出 {len(D)} 行，未落盘")
        return
    idem.write_csv(D, OUT)
    idem.mark_done("extract_values", fp, [OUT],
                   note="FULL REBUILD — 已确认 --force-renumber" if a.force_renumber else "")

    print(f"抽取 {len(D)} 条数值，来自 {D.pdf.nunique()} 篇论文")
    print("\n按性质:")
    print(D.property.value_counts().to_string())
    print(f"\n带页码: {int((D.page > 0).sum())}；带表/图定位: {int((D.table_figure != '').sum())}")
    print(f"带温度标注: {int((D.temperature_K != '').sum() + (D.temperature_C != '').sum())}")
    print(f"发射带归属: ")
    print(D[D.property == "emission_nm"].emission_assignment.value_counts().to_string())
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
