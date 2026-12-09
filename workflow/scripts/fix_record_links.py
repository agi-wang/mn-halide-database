#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fix_record_links.py — 接上「数值 → 化合物 → 结构」链路

修审计里的两个 blocker：
  ① 291 条 `value_status=assigned` 的 `compound_id` 为空（原文只给缩写式）；
  ② 3,176 条 assigned 的 `structure_id` 全空，结构—性质配对只能间接猜。

三级匹配（从严到宽，逐级降置信，全部留痕）
  1. 缩写式展开 → 元素签名（与 compounds.signature 同构，字母序）→ 化合物注册表精确命中
  2. 化合物未注册，但结构库里有同签名 CIF → 借该结构的 compound_id（rule=cif_formula_match）
  3. 化合物已注册但**没有 CIF**，而结构库里有「重原子组成相同、仅 H 数差 ≤4」的溶剂化物
     → 借该结构做几何代理（rule=near_hydrate_solvate，note 记 ΔH），compound_id 不动

structure_id 回填规则（多晶型时确定性优先序）：有作者报告键长 → 测定温度低 → COD 号小。

新增列
  measurements: link_status / structure_link_rule / structure_link_n / structure_link_note
  series:       structure_link_rule
幂等：只由输入内容决定，重跑字节不变；不改任何 measurement_id（精读包安全）。
用法：python scripts/fix_record_links.py [--force]
"""
import csv
import io
import os
import re
import sys
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import idem  # noqa: E402

WS = str(Path(__file__).resolve().parents[1])
COL = os.path.join(WS, "03_curated", "collected")
MEAS = os.path.join(COL, "measurements.csv")
SER = os.path.join(COL, "series.csv")
COMP = os.path.join(COL, "compounds.csv")
STRUCT = os.path.join(COL, "structures.csv")

NEW_M = ["link_status", "structure_link_rule", "structure_link_n", "structure_link_note"]
KEEP_STATUS = ("formula_match", "cif_formula_match", "formula_near_hydrate")

ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu
Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd
Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U
Np Pu Am Cm Bk Cf Es Fm Md No Lr""".split())

MULTI_TOKENS = ("混相", "glass", "掺杂", "共组装", "固溶", "doped", "薄膜", "纳米晶")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd), rd.fieldnames


def write_csv(rows, path, cols):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    idem.atomic_write_text(path, buf.getvalue())


# ---------------------------------------------------------------- 分子式解析
def _parse_expr(expr):
    stack = [{}]
    i, n = 0, len(expr)
    while i < n:
        c = expr[i]
        if c == "(":
            stack.append({})
            i += 1
        elif c == ")":
            if len(stack) == 1:
                return None
            sub = stack.pop()
            i += 1
            m = re.match(r"(\d+(?:\.\d+)?)", expr[i:])
            mult = 1.0
            if m:
                mult = float(m.group(1))
                i += m.end()
            for k, v in sub.items():
                stack[-1][k] = stack[-1].get(k, 0) + v * mult
        elif c.isupper():
            m = re.match(r"([A-Z][a-z]?)", expr[i:])
            el = m.group(1)
            if el not in ELEMENTS:
                return None
            i += m.end()
            m2 = re.match(r"(\d+(?:\.\d+)?)", expr[i:])
            k = 1.0
            if m2:
                k = float(m2.group(1))
                i += m2.end()
            stack[-1][el] = stack[-1].get(el, 0) + k
        elif c in " \t·*+,":
            i += 1
        else:
            return None
    if len(stack) != 1:
        return None
    return stack[0] or None


def _balance(s):
    """丢掉多余的右括号（原文常有「（= C16H40Cl4MnN，推算式）」这类尾括号）"""
    out, depth = [], 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                continue
            depth -= 1
        out.append(ch)
    return "".join(out) + ")" * depth


def signature_of(text):
    """字符串 -> 与 compounds.signature 同构的签名（元素符号字母序，等于 1 也写数字）"""
    if not text:
        return None, "empty"
    raw = text.strip()
    for tok in MULTI_TOKENS:
        if tok in raw:
            return None, "multi_component"
    cands = [raw]
    for sep in ("=", "＝"):
        if sep in raw:
            cands.insert(0, raw.split(sep, 1)[1])
    cands.append(re.sub(r"[（）]", "", raw))
    for cand in cands:
        cand = cand.replace("（", "(").replace("）", ")")
        cand = re.sub(r"[^A-Za-z0-9().·*:,]", "", cand).replace(":", "")
        counts = _parse_expr(_balance(cand))
        if not counts or "Mn" not in counts:
            continue
        ints, ok = {}, True
        for el, v in counts.items():
            if abs(v - round(v)) > 0.02:
                ok = False
                break
            ints[el] = int(round(v))
        if not ok:
            continue
        return ",".join(f"{el}{ints[el]}" for el in sorted(ints)), "ok"
    return None, "unparsed"


def counts_of(sig):
    out = {}
    if not sig:
        return None
    for x in sig.split(","):
        m = re.match(r"([A-Z][a-z]?)(\d+)$", x)
        if not m:
            return None
        out[m.group(1)] = int(m.group(2))
    return out


def heavy_key(counts):
    """去掉 H 的组成键：同晶型不同溶剂化物/水合物在重原子上完全一致"""
    if not counts:
        return None
    return tuple(sorted((k, v) for k, v in counts.items() if k != "H"))


def main():
    force = "--force" in sys.argv
    meas, mcols = read_csv(MEAS)
    ser, scols = read_csv(SER)
    comp, _ = read_csv(COMP)
    struct, _ = read_csv(STRUCT)

    fp = idem.fingerprint([MEAS, SER, COMP, STRUCT,
                           os.path.join(WS, "scripts", "fix_record_links.py")])
    outputs = [MEAS, SER, STRUCT]
    if not force and idem.should_skip("record_links", fp, outputs):
        print("skip (up-to-date)")
        return

    sig2cid = {}
    for r in comp:
        sig2cid.setdefault(r["signature"], []).append(r["compound_id"])
    cid_sig = {r["compound_id"]: r["signature"] for r in comp}
    cid2cif = {r["compound_id"]: [x for x in (r["cifs"] or "").split(";") if x] for r in comp}
    srow = {r["structure_id"]: r for r in struct}

    sig2struct = defaultdict(list)
    for r in struct:
        sig, _why = signature_of(r.get("formula") or "")
        if sig:
            sig2struct[sig].append(r["structure_id"])
    heavy_idx = defaultdict(list)
    for sig in sig2struct:
        c = counts_of(sig)
        hk = heavy_key(c)
        if hk:
            heavy_idx[hk].append((c.get("H", 0), sig))

    def rank(sid):
        """代表结构的优先序：有作者报告键长 → 温度低 → COD 号小"""
        r = srow[sid]
        has_geom = 0 if r.get("geom_status") == "author_reported" else 1
        try:
            tv = float(r.get("structure_temperature") or "")
        except (TypeError, ValueError):
            tv = 9e9
        try:
            cv = int(sid)
        except ValueError:
            cv = 10 ** 12
        return (has_geom, tv, cv)

    def pick_structure(cid):
        """→ (structure_id, rule, n_candidates, note)"""
        cifs = [c for c in cid2cif.get(cid, []) if c in srow]
        if len(cifs) == 1:
            return cifs[0], "single_cif", 1, ""
        if len(cifs) > 1:
            return sorted(cifs, key=rank)[0], "multi_cif_pick", len(cifs), ""
        own = counts_of(cid_sig.get(cid, ""))
        hk = heavy_key(own)
        if not hk:
            return "", "no_cif", 0, ""
        cands = []
        for h, csig in heavy_idx.get(hk, []):
            dh = own.get("H", 0) - h
            if dh == 0 or abs(dh) > 4:
                continue
            for s in sig2struct[csig]:
                if s in srow and srow[s]["compound_id"] != cid:
                    cands.append((abs(dh), s))
        if not cands:
            return "", "no_cif", 0, ""
        cands.sort(key=lambda x: (x[0], rank(x[1])))
        best = cands[0][1]
        return (best, "near_hydrate_solvate", len(cands),
                f"solvate_proxy:dH={cands[0][0]} src={srow[best]['cod_id']}")

    # ---- ① 化合物断链 ----
    lstat = Counter()
    for r in meas:
        if (r.get("compound_id") or "").strip():
            prev = (r.get("link_status") or "").strip()
            r["link_status"] = prev if prev in KEEP_STATUS else "provided"
            lstat[r["link_status"]] += 1
            continue
        sig, why = signature_of(r.get("rt_compound_formula") or "")
        cids = sig2cid.get(sig, []) if sig else []
        if len(cids) == 1:
            r["compound_id"] = cids[0]
            r["link_status"] = "formula_match"
        elif sig and sig2struct.get(sig):
            cand = {srow[s]["compound_id"] for s in sig2struct[sig] if s in srow}
            if len(cand) == 1:
                r["compound_id"] = cand.pop()
                r["link_status"] = "cif_formula_match"
            else:
                r["link_status"] = "unmatched_ambiguous"
        else:
            r["link_status"] = "unmatched_" + (why if not cids else "ambiguous")
        lstat[r["link_status"]] += 1

    # ---- ② 结构链接 ----
    sl = Counter()
    for r in meas:
        if r.get("sp_review_status"):
            sl["preserved_evidence_review"] += 1
            continue
        cid = (r.get("compound_id") or "").strip()
        if not cid:
            r["structure_id"], r["structure_link_rule"] = "", "no_compound"
            r["structure_link_n"], r["structure_link_note"] = "", ""
            sl["no_compound"] += 1
            continue
        sid, rule, nalt, note = pick_structure(cid)
        r["structure_id"] = sid
        r["structure_link_rule"] = rule
        r["structure_link_n"] = nalt
        r["structure_link_note"] = note
        sl[rule] += 1

    for r in ser:
        cid = (r.get("compound_id") or "").strip()
        if not cid:
            r["structure_link_rule"] = "no_compound"
            continue
        sid, rule, _n, _note = pick_structure(cid)
        if not (r.get("structure_id") or "").strip():
            r["structure_id"] = sid
        r["structure_link_rule"] = rule

    write_csv(meas, MEAS, mcols + [c for c in NEW_M if c not in mcols])
    write_csv(ser, SER, scols + ([] if "structure_link_rule" in scols else ["structure_link_rule"]))

    assigned = [r for r in meas if r["value_status"] == "assigned"]
    linked = [r for r in assigned if (r.get("structure_id") or "").strip()]
    idem.mark_done("record_links", fp, outputs, note=f"assigned_linked={len(linked)}")

    print("=" * 70)
    print("① 化合物链接")
    for k, v in lstat.most_common():
        print(f"  {k:26} {v}")
    print("\n② 结构链接（全表）")
    for k, v in sl.most_common():
        print(f"  {k:26} {v}")
    print(f"\n  assigned 行挂上结构：{len(linked)} / {len(assigned)}")
    print(f"  涉及化合物 {len({r['compound_id'] for r in linked})}，结构 "
          f"{len({r['structure_id'] for r in linked})}")
    print(f"  溶剂化物代理：{sl.get('near_hydrate_solvate', 0)} 行")
    print(f"  写出 {MEAS}\n       {SER}")


if __name__ == "__main__":
    main()
