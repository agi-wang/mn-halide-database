#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按页从 PDF 全文抽取测量条件（对应规范 §10.2），回填 measurements 并输出 conditions.csv。

设计原则（避免"串条件"）：
  1. 只用**同一页**的原文，不跨页、不用论文级默认值硬套；
  2. 先定位测量值锚点（value_raw 的数字）的 ±WINDOW 字符窗口，窗口内命中记 high，
     同页命中记 medium，全文命中记 low 且标 paper_scope（训练集默认不用 low）；
  3. 已有非空值一律保留（人工/上游结果优先），只填空格；
  4. 幂等：重复运行产物字节一致。

用法：
  python scripts/build_conditions.py [--force]
"""
import os
import re
import sys
import csv
import json
import hashlib
import argparse
from collections import defaultdict, Counter

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(WS, "03_curated", "collected")
TXT = os.path.join(WS, "02_extracted", "pdf_text")
MEAS = os.path.join(D, "measurements.csv")
OUT = os.path.join(D, "conditions.csv")
LOG = os.path.join(WS, "05_deliverables", "reports", "conditions_report.json")

WINDOW = 700          # 锚点前后字符窗口
PAGE_FALLBACK = True  # 窗口找不到时退化为整页

# ── 值抽取器：每个字段一组候选正则，按顺序取第一个命中 ────────────────────
NUM = r"(\d{2,4}(?:\.\d+)?)"

PAT = {
    # 激发：必须出现明确的字母部分（ex/exc/excitation/lexcitation），
    # 否则 "λ = 528 nm" 会被误读成 λex（曾经的真实 bug）。
    "excitation_nm": [
        r"(?:λ|lam(?:bda)?)\s*(?:ex|exc|excit\w*)\s*[=:≈~]\s*" + NUM,
        r"\bex(?:c|cit\w*)\s*[=:≈~]\s*" + NUM + r"\s*nm",
        r"\bexcitation\s+(?:wavelength\s+)?(?:of\s+|at\s+|=\s*)" + NUM,
        r"\bexcited\s+at\s+(?:a\s+wavelength\s+of\s+)?" + NUM,
        r"under\s+(?:the\s+)?excitation\s+of\s+(?:a\s+)?" + NUM,
        r"\bl?excitation\s*[=:≈~]\s*" + NUM,
        r"\b[λl]\s*ex\s*[=:]\s*" + NUM,
        # 注意：不要加 "λmax = N" —— λmax 是发射峰位，不是激发波长（曾误抽 56 条）
    ],
    "monitoring_nm": [
        r"(?:λ|lam(?:bda)?)\s*(?:em|emiss?\w*)\s*[=:≈~]\s*" + NUM,
        r"\blemission\s*[=:≈~]\s*" + NUM + r"\s*nm",
        r"\bmonitored\s+at\s+" + NUM,
        r"emission\s+(?:maximum|peak|band|wavelength)\s+(?:at\s+|of\s+|around\s+|=\s*)" + NUM,
        r"\blem\s*[=:≈~]\s*" + NUM,
    ],
}

# 样品态：按"物理测量形态"排序，先具体后笼统；hit 越长越可信
SAMPLE_STATE = [
    ("single_crystal", r"single[-\s]?crystal(?:s)?\s+(?:sample|plate|platelet|specimen)|"
                       r"(?:measured|recorded|collected)\s+on\s+(?:a\s+)?single[-\s]?crystal"),
    ("thin_film", r"(?:thin\s+film|film\s+sample|spin[-\s]?coat|drop[-\s]?cast)"),
    ("powder", r"(?:powder(?:ed)?\s+sample|as[-\s]?synthesi[sz]ed\s+powder|"
               r"polycrystalline\s+powder|ground\s+powder|"
               r"(?:measured|recorded|collected)\s+on\s+(?:the\s+)?powder|"
               r"powder(?:ed)?\s+(?:was|were)\s+(?:measured|used))"),
    ("solution", r"(?:in\s+(?:a\s+)?solution|solution\s+sample|dissolved\s+in|"
                 r"\d+\s*(?:mg|mmol)\s+(?:of\s+\w+\s+)?dissolved)"),
    ("doped", r"(?:\d+(?:\.\d+)?\s*%\s*(?:Sb|Bi|Mn|dop)|doped\s+(?:with|crystal|sample|film)|"
              r"dopant\s+concentration|doping\s+(?:ratio|level|concentration))"),
    ("pellet", r"(?:KBr\s+pellet|pressed\s+pellet|pellet\s+sample)"),
    ("glass", r"(?:glass(?:y)?\s+(?:matrix|state)|melt[-\s]?quenched)"),
    ("polycrystalline", r"polycrystalline\s+(?:sample|powder|film)"),
]

ATMOSPHERE = [
    ("vacuum", r"(?:under\s+(?:a\s+)?(?:dynamic\s+|high\s+)?vacuum|in\s+vacuo|vacuum\s+condition)"),
    ("N2", r"(?:under\s+(?:a\s+)?N2\s+(?:atmosphere|flow)|nitrogen\s+atmosphere|N2\s+atmosphere|under\s+nitrogen)"),
    ("Ar", r"(?:under\s+(?:a\s+)?Ar\s+(?:atmosphere|flow)|argon\s+atmosphere|under\s+argon)"),
    ("air", r"(?:in\s+air|under\s+(?:ambient\s+)?air|ambient\s+(?:air|atmosphere|conditions)|exposed\s+to\s+air)"),
]

SOLVENT = ["DMF", "DMSO", "water", "aqueous", "ethanol", "methanol", "acetonitrile",
           "dichloromethane", "chloroform", "toluene", "acetone", "THF",
           "ethyl acetate", "cyclohexane", "hexane", "isopropanol"]

METHOD_PLQY = [
    ("integrating_sphere", r"(?:integrating\s+sphere|BaSO4\s+coated\s+sphere)"),
    ("absolute", r"absolute\s+(?:PL\s+)?(?:QY|quantum\s+yield)"),
    ("relative", r"(?:relative\s+(?:PL\s+)?(?:QY|quantum\s+yield)|comparative\s+method|"
                 r"reference\s+(?:dye|standard))"),
]
INSTRUMENT = (r"(?:Edinburgh\s+(?:Instruments\s+)?(?:FS5|FLS9|FLS1000|FLS920)|"
              r"Horiba(?:[- ]Jobin[- ]Yvon)?\s*(?:FluoroLog|Fluorolog|iHR)?|"
              r"PerkinElmer\s+(?:LS-?55|LS-?45)|Hitachi\s+F-?7000|"
              r"Shimadzu\s+(?:RF-?6000|UV-?3600)|Agilent\s+Cary|"
              r"FLS\d{3,4}|FS5|FluoroLog-?3)")

METHOD_LIFE = [
    ("TCSPC", r"(?:TCSPC|time[-\s]?correlated\s+single[-\s]?photon)"),
    ("streak_camera", r"streak\s+camera"),
    ("multi_exponential_fit", r"(?:double|triple|bi|tri)[-\s]?exponential\s+fit|"
                              r"multi[-\s]?exponential\s+fit"),
    ("single_exponential_fit", r"single[-\s]?exponential\s+fit"),
]

# 单位必须是独立的 K（排除 K+ / K-1 / K·min / Kα 等）
KUNIT = r"K(?![\w+\-−/·αβ])"
TEMP_PAT = [
    r"(?:at|under|temperature\s+of|T\s*=)\s*(\d{2,3}(?:\.\d+)?)\s*" + KUNIT,
    r"(\d{2,3}(?:\.\d+)?)\s*" + KUNIT,
]
RT_PAT = (r"(?:\broom\s+temperature|\bambient\s+temperature|\bR\.\s?T\.|"
          r"\b298\s*" + KUNIT + r")")

# 温度必须落在"光学测量"语境里，否则 80 K 是变温区间端点、150 K 是单晶衍射温度
PL_CTX = (r"(?:photoluminescence|\bPL\b|luminescen|emission|excitat|spectr(?:um|a|al)|"
          r"quantum\s+yield|PLQY|lifetime|decay|TRPL|PLE|phosphorescen)")
TEMP_BAD = (r"(?:diffractometer|ω-scan|omega[-\s]?scan|Cryostream|refinement|Rietveld|"
            r"SCXRD|single[-\s]?crystal\s+X-ray|Mo\s*Kα|Cu\s*Kα|"
            r"range\s+(?:of|from)|from\s+\d+\s*(?:to|–|-|~)\s*\d+\s*K|"
            r"between\s+\d+\s*(?:and|–|-)\s*\d+\s*K|"
            r"temperature[-\s]?dependent|variable[-\s]?temperature|"
            r"K\s*(?:min|/min|·min)|heating\s+rate|cooling\s+rate|"
            r"thermal\s+(?:stability|decomposition)|TGA|weight\s+loss)")


def sentence_spans(text):
    """按句切分（保留偏移，便于取证据）。"""
    out = []
    start = 0
    for m in re.finditer(r"(?<=[.;。])\s+|\n{2,}", text):
        if m.start() > start:
            out.append((start, m.start()))
        start = m.end()
    if start < len(text):
        out.append((start, len(text)))
    return out


def find_pl_temperature(text):
    """只在"光致发光语境 + 非变温/非衍射语境"的句子里取温度。

    返回 (value|None, evidence, is_variable)。
    is_variable=True 表示该页 PL 是变温测量，但无法定位该条数据对应温度 → 必须留空。
    """
    variable = False
    for a, b in sentence_spans(text):
        seg = text[a:b]
        if not re.search(PL_CTX, seg, re.I):
            continue
        if re.search(TEMP_BAD, seg, re.I):
            if re.search(r"temperature[-\s]?dependent|range\s+(?:of|from)|"
                         r"from\s+\d+\s*(?:to|–|-|~)\s*\d+\s*K|variable[-\s]?temperature",
                         seg, re.I):
                variable = True
            continue
        m = re.search(RT_PAT, seg, re.I)
        if m:
            return 298.15, seg.strip()[:120], variable
        for p in TEMP_PAT:
            mm = re.search(p, seg, re.I)
            if not mm:
                continue
            try:
                v = float(mm.group(1))
            except ValueError:
                continue
            if 10 <= v <= 500:
                return v, seg.strip()[:120], variable
    return None, "", variable

CONC_PAT = r"(\d+(?:\.\d+)?)\s*(mM|mmol/L|mol/L|M|mg/mL|wt%)\b"


def sig8(x):
    return hashlib.sha1(x.encode("utf-8", "replace")).hexdigest()[:8]


def load(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows, cols):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)


def blank(v):
    return (v or "").strip() in ("", "nan", "None", "N/A", "not_reported", "NA")


# ── 抽取核心 ────────────────────────────────────────────────────────────────
def find_num(pats, text, lo, hi):
    for p in pats:
        for m in re.finditer(p, text, re.I):
            for g in m.groups():
                if not g:
                    continue
                try:
                    v = float(g)
                except ValueError:
                    continue
                if lo <= v <= hi:
                    return v, m.group(0)
    return None, ""


def find_labeled(pairs, text):
    """返回 (label, 命中片段)；pairs 是按优先级排列的 (label, regex)。"""
    for label, pat in pairs:
        m = re.search(pat, text, re.I)
        if m:
            return label, m.group(0)[:80]
    return "", ""


def find_solvent(text):
    for s in SOLVENT:
        m = re.search(r"\b" + re.escape(s) + r"\b", text, re.I)
        if m:
            return s
    return ""


def find_temp(text):
    if re.search(RT_PAT, text, re.I):
        m = re.search(RT_PAT, text, re.I)
        # 室温优先，但如果同段有明确 K 值则用 K
        for p in TEMP_PAT:
            mm = re.search(p, text, re.I)
            if mm:
                try:
                    v = float(mm.group(1))
                except ValueError:
                    continue
                if 10 <= v <= 600:
                    return v, mm.group(0)
        return 298.15, m.group(0)
    for p in TEMP_PAT:
        for mm in re.finditer(p, text, re.I):
            try:
                v = float(mm.group(1))
            except ValueError:
                continue
            if 10 <= v <= 600:
                return v, mm.group(0)
    return None, ""


def anchor_windows(page_text, value_raw):
    """以测量值数字为中心取窗口；找不到则返回整页。"""
    digits = re.sub(r"[^\d.]", "", value_raw or "")
    digits = digits.rstrip(".")
    if not digits:
        return [], False
    # 去掉末尾 0 的变体也试一下（525.0 -> 525）
    variants = {digits}
    if digits.endswith(".0"):
        variants.add(digits[:-2])
    spans = []
    for v in variants:
        for m in re.finditer(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", page_text):
            spans.append((max(0, m.start() - WINDOW), min(len(page_text), m.end() + WINDOW)))
    if not spans:
        return [], False
    spans.sort()
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged[:4]], True


def extract_from_span(span_text):
    """在一个文本片段内抽取全部条件字段。"""
    out = {}
    v, ev = find_num(PAT["excitation_nm"], span_text, 200, 900)
    if v:
        out["excitation_nm"], out["_ev_exc"] = v, ev
    v, ev = find_num(PAT["monitoring_nm"], span_text, 200, 1200)
    if v:
        out["monitoring_nm"], out["_ev_mon"] = v, ev
    lab, ev = find_labeled(SAMPLE_STATE, span_text)
    if lab:
        out["sample_state"], out["_ev_state"] = lab, ev
    lab, ev = find_labeled(ATMOSPHERE, span_text)
    if lab:
        out["atmosphere"], out["_ev_atm"] = lab, ev
    s = find_solvent(span_text)
    if s:
        out["solvent"] = s
    lab, ev = find_labeled(METHOD_PLQY, span_text)
    if lab:
        out["method_plqy"] = lab
    m = re.search(INSTRUMENT, span_text, re.I)
    if m:
        out["instrument"] = m.group(0)[:40]
    lab, ev = find_labeled(METHOD_LIFE, span_text)
    if lab:
        out["method_lifetime"] = lab
    t, ev, var = find_pl_temperature(span_text)
    if t is not None:
        out["temperature_K"] = round(t, 2)
        out["_ev_temp"] = ev
    if var:
        out["_temp_variable"] = True
    m = re.search(CONC_PAT, span_text)
    if m:
        out["concentration"] = f"{m.group(1)}{m.group(2)}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="忽略幂等标记强制重算")
    args = ap.parse_args()

    M = load(MEAS)
    cols = list(M[0].keys())

    # 记录本次新增的列（幂等：列已在则不加）
    extra = ["cond_id", "cond_scope", "cond_confidence", "cond_evidence", "temp_variable"]
    for c in extra:
        if c not in cols:
            cols.append(c)
    for r in M:
        for c in extra:
            r.setdefault(c, "")

    pages_cache = {}

    def pages_for(src):
        key = os.path.basename(src)[:-4]
        if key not in pages_cache:
            p = os.path.join(TXT, key + ".txt")
            if os.path.exists(p):
                with open(p, encoding="utf-8", errors="replace") as f:
                    pages_cache[key] = f.read().split("\f")
            else:
                pages_cache[key] = None
        return pages_cache[key]

    stat = Counter()
    scope_stat = Counter()
    field_hits = Counter()
    FIELDS = ["excitation_nm", "monitoring_nm", "sample_state", "atmosphere",
              "solvent", "method_plqy", "instrument", "method_lifetime",
              "temperature_K", "concentration"]

    assigned = [r for r in M if r.get("value_status") == "assigned"]
    cond_rows = {}

    for i, r in enumerate(assigned):
        src = r.get("source_file", "")
        pages = pages_for(src)
        if not pages:
            stat["no_fulltext"] += 1
            continue
        try:
            pg = int(float(r.get("page") or 0))
        except ValueError:
            pg = 0
        if not (1 <= pg <= len(pages)):
            stat["bad_page"] += 1
            continue
        page_text = pages[pg - 1]

        found = {}          # field -> (value, confidence)
        ev_parts = []       # 抽到的原文证据片段（每条条件都能溯源）
        temp_var = False

        spans, anchored = anchor_windows(page_text, r.get("value_raw", ""))
        if spans:
            for a, b in spans:
                seg = page_text[a:b]
                raw = extract_from_span(seg)
                if raw.pop("_temp_variable", False):
                    temp_var = True
                for k in [x for x in list(raw) if x.startswith("_ev_")]:
                    if raw[k]:
                        ev_parts.append(f"{k[4:]}={raw.pop(k)}")
                for k, v in raw.items():
                    if k not in found:
                        found[k] = (v, "high")
        # 同页兜底：medium（只补窗口没抽到的字段）
        page_level = extract_from_span(page_text)
        if page_level.pop("_temp_variable", False):
            temp_var = True
        for k in [x for x in list(page_level) if x.startswith("_ev_")]:
            page_level.pop(k)
        for k, v in page_level.items():
            if k not in found:
                found[k] = (v, "medium")

        if not found and not temp_var:
            stat["no_condition"] += 1
            continue

        # 回填（不覆盖已有非空值）
        filled = 0
        method_parts = []
        own = None
        try:
            own = float((r.get("value_normalized") or "").strip())
        except ValueError:
            own = None
        for k, (v, conf) in found.items():
            # 硬保护：λex 与同一条测量值相等 → 几乎必然是抽错（λmax 被读成 λex）
            if k == "excitation_nm" and own is not None and abs(float(v) - own) < 0.5 \
                    and r.get("property") in ("emission_nm", "monitoring_nm"):
                stat["drop_exc_equals_em"] += 1
                continue
            if k == "monitoring_nm" and own is not None and abs(float(v) - own) < 0.5 \
                    and r.get("property") == "excitation_nm":
                stat["drop_mon_equals_exc"] += 1
                continue
            if k == "temperature_K":
                if blank(r.get("temperature_value")):
                    r["temperature_value"] = str(v)
                    r["temperature_unit"] = "K"
                    filled += 1
                    field_hits["temperature_K"] += 1
                    r["cond_confidence"] = max(r.get("cond_confidence") or "", conf,
                                               key=lambda x: {"low": 0, "medium": 1, "high": 2}.get(x, -1))
            elif k in ("method_plqy", "method_lifetime", "instrument"):
                method_parts.append(f"{k}={v}")
                field_hits[k] += 1
            elif k in cols:
                if blank(r.get(k)):
                    r[k] = str(v)
                    filled += 1
                    field_hits[k] += 1
                    r["cond_confidence"] = max(r.get("cond_confidence") or "", conf,
                                               key=lambda x: {"low": 0, "medium": 1, "high": 2}.get(x, -1))
        ev_parts = [" ".join(x.split()) for x in ev_parts]
        if method_parts and blank(r.get("method")):
            r["method"] = ";".join(sorted(set(method_parts)))
            filled += 1
        if temp_var and blank(r.get("temp_variable")):
            r["temp_variable"] = "1"
        r["cond_evidence"] = " | ".join(ev_parts)[:300]
        if not filled:
            stat["already_filled"] += 1

        # condition 组：同 pdf + 同化合物（同一篇论文的同一个样品，条件基本一致）；
        # 页只作定位信息，不参与分组——否则同一样品的发射与 PLQY 分在不同页就配不上。
        cid = f"C-{sig8(src)}-{r.get('compound_id') or 'X'}"
        r["cond_id"] = cid
        r["cond_scope"] = "page_window" if any(v[1] == "high" for v in found.values()) else "page"
        scope_stat[r["cond_scope"]] += 1
        stat["n_cond_ids"] += 1

        if cid not in cond_rows:
            cond_rows[cid] = {
                "condition_id": cid, "pdf": src, "page": pg,
                "compound_id": r.get("compound_id", ""),
                "sample_state": "", "atmosphere": "", "solvent": "",
                "concentration": "", "temperature_K": "",
                "excitation_nm": "", "monitoring_nm": "",
                "method_plqy": "", "method_lifetime": "", "instrument": "",
                "scope": r["cond_scope"], "temp_variable": "", "n_measurements": 0,
            }
        cr = cond_rows[cid]
        cr["n_measurements"] += 1
        if r.get("temp_variable") == "1":
            cr["temp_variable"] = "1"
        # 方法类字段：measurements 里只合并到 method 一列，conditions 表保留细分
        for mp in method_parts:
            if "=" in mp:
                mk, mv = mp.split("=", 1)
                if blank(cr.get(mk)):
                    cr[mk] = mv
        for k in FIELDS:
            if k in ("method_plqy", "method_lifetime", "instrument"):
                continue
            v = r.get("temperature_value") if k == "temperature_K" else r.get(k)
            if blank(cr.get(k)) and not blank(v):
                cr[k] = str(v)

    # 输出 conditions.csv
    ccols = ["condition_id", "pdf", "page", "compound_id", "sample_state", "atmosphere",
             "solvent", "concentration", "temperature_K", "temp_variable", "excitation_nm",
             "monitoring_nm", "method_plqy", "method_lifetime", "instrument", "scope",
             "n_measurements"]
    write(OUT, sorted(cond_rows.values(), key=lambda x: x["condition_id"]), ccols)
    write(MEAS, M, cols)

    # ── 报告：抽取率与同条件配对增益 ──────────────────────────────────────
    n = len(assigned)
    rep = {
        "assigned_rows": n,
        "rows_with_cond_id": stat["n_cond_ids"],
        "condition_groups": len(cond_rows),
        "no_condition": stat["no_condition"],
        "field_fill_rate": {k: round(field_hits[k] / n * 100, 1) for k in FIELDS},
        "scope": dict(scope_stat),
    }

    # 同条件严格配对：同 cond_id 内出现 emission+PLQY+lifetime
    byc = defaultdict(lambda: defaultdict(set))
    for r in M:
        if r.get("value_status") != "assigned" or not r.get("cond_id"):
            continue
        byc[r["cond_id"]][r.get("compound_id") or "X"].add(r["property"])
    strict = sum(1 for c in byc.values() for v in c.values()
                 if {"emission_nm", "plqy_pct"} <= v)
    strict3 = sum(1 for c in byc.values() for v in c.values()
                  if {"emission_nm", "plqy_pct", "lifetime"} <= v)
    rep["variable_temperature_rows"] = sum(1 for r in M if r.get("temp_variable") == "1")
    rep["cond_level_emission_plqy"] = strict
    rep["cond_level_triplet"] = strict3

    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)

    print(f"assigned {n} 行 → 建成 {len(cond_rows)} 个 condition 组（覆盖 {stat['n_cond_ids']} 行）")
    print(f"  无可用条件: {stat['no_condition']} 行（{stat['no_fulltext']} 缺全文 / {stat['bad_page']} 页码越界）")
    print("  字段填充率:")
    for k in FIELDS:
        print(f"    {k:16} {field_hits[k]:>5}/{n} {field_hits[k]/n*100:5.1f}%")
    print(f"  同条件(cond_id)内 发射+PLQY: {strict} 组；三标签: {strict3} 组")
    print(f"  → {OUT}")


if __name__ == "__main__":
    main()
