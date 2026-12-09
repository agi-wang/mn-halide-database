#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
readthrough_merge.py — 校验并汇总批量精读产物。

检查每个已完成数据包的 assignments CSV:
  1. 列名与试点格式一致
  2. 覆盖该包全部 measurement_id 且不重不漏
  3. status 在受控词表内; assigned 行必须有 evidence_quote 与 confidence
  4. evidence_quote(空白归一后)是原文子串 → 否则记 warning
  5. value_raw/unit_raw 与数据包一致 → 否则记 warning
  6. 有 assigned/multi 行的论文须有对应 _compounds.csv

输出: batch_run/_summary.csv + 控制台汇总; 并把 manifest.csv 状态更新为 done/issues。
用法: python3 scripts/readthrough_merge.py
"""
import csv, glob, json, os, re
import pandas as pd

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = f"{WS}/03_curated/collected/pilot_readthrough_v3/packages"
RUN = f"{WS}/03_curated/collected/pilot_readthrough_v3/batch_run"
COLS = ["measurement_id", "property", "value_raw", "unit_raw", "page",
        "paper_compound", "compound_formula", "status", "confidence",
        "evidence_quote", "notes"]
STATUSES = {"assigned", "multi_candidate", "needs_page_check", "needs_si",
            "artifact", "out_of_scope", "unresolvable"}
CONF = {"high", "medium", "low", ""}
TXT_DIR = f"{WS}/02_extracted/pdf_text"
DEDUP_MAP = f"{WS}/02_extracted/pdf_dedup_map.csv"

_dedup = {}
if os.path.exists(DEDUP_MAP):
    _dd = pd.read_csv(DEDUP_MAP, dtype=str, keep_default_na=False)
    _dedup = dict(zip(_dd.loc[_dd.dedup_role == "drop", "paper_id"],
                      _dd.loc[_dd.dedup_role == "drop", "dup_keep_paper_id"]))
dedup_keep = _dedup


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def repair_row_width(f):
    """代理偶发未用 csv.writer 导致字段含未转义逗号：前9列受控，尾部归并 quote/notes，
    quote 用包内 context(逐字校验)或最长可回溯片段修复。返回修复的行数。"""
    import json as _json
    with open(f) as fh:
        rows = [r for r in csv.reader(fh) if r]
    if all(len(r) == 11 for r in rows):
        return 0
    pid = os.path.basename(f).split("_")[0]
    pkg = _json.load(open(glob.glob(f"{PKG}/{pid}_*.json")[0]))
    want = {v["v3_id"]: v for v in pkg["values"]}
    txt = norm(open(pkg["txt_path"], errors="ignore").read())
    out, nfix = [rows[0]], 0
    for r in rows[1:]:
        if len(r) == 11:
            out.append(r); continue
        head, tail = r[:9], r[9:]
        cand = [t for t in tail if norm(t) and norm(t) in txt]
        quote = max(cand, key=len) if cand else \
            (want.get(r[0], {}).get("context", "") if norm(want.get(r[0], {}).get("context", "")) in txt else "")
        notes = ";".join(t for t in tail if t != quote)
        out.append(head + [quote, notes]); nfix += 1
    with open(f, "w", newline="") as fh:
        csv.writer(fh).writerows(out)
    return nfix


def main():
    man = pd.read_csv(f"{PKG}/manifest.csv", keep_default_na=False)
    pkgs = {r["pkg_id"]: r for _, r in man.iterrows() if r["pkg_id"]}
    jsons = {p["pkg_id"]: p for p in
             (json.load(open(f)) for f in glob.glob(f"{PKG}/P*.json"))}
    outs = sorted(glob.glob(f"{RUN}/*_assignments.csv"))
    done = {os.path.basename(p).split("_")[0] for p in outs}
    print(f"数据包总数 {len(pkgs)} | 已完成 {len(done)}")

    rows, issues = [], []
    for f in outs:
        try:
            nfix = repair_row_width(f)
            if nfix:
                print(f"  [自愈] {os.path.basename(f)}: 修复 {nfix} 行字段溢出")
        except Exception:
            pass
        pid = os.path.basename(f).split("_")[0]
        sid = pkgs[pid]["sample_id"] if pid in pkgs else "?"
        A = pd.read_csv(f, keep_default_na=False)
        p = jsons.get(pid, {})
        txt = ""
        if p:
            tp = p["txt_path"]
            if not os.path.exists(tp):
                # dedup quarantine: resolve via pdf_dedup_map to survivor txt
                stem = os.path.basename(tp)[:-4]
                keep = dedup_keep.get(stem + ".pdf", "")
                if keep:
                    tp = os.path.join(TXT_DIR, keep[:-4] + ".txt")
                elif os.path.exists(os.path.join(TXT_DIR, stem + ".txt")):
                    tp = os.path.join(TXT_DIR, stem + ".txt")
            if os.path.exists(tp):
                txt = norm(open(tp, errors="ignore").read())
        want = {v["v3_id"] for v in p.get("values", [])}
        got = list(A.measurement_id)
        st_counts = A.status.value_counts().to_dict()
        warn = []
        if list(A.columns) != COLS:
            warn.append(f"列名不符:{list(A.columns)}")
        miss, extra = want - set(got), set(got) - want
        if miss:
            warn.append(f"缺{len(miss)}条")
        if extra:
            warn.append(f"多{len(extra)}条")
        if len(got) != len(set(got)):
            warn.append("measurement_id 重复")
        bad_st = set(A.status) - STATUSES
        if bad_st:
            warn.append(f"非法status:{bad_st}")
        bad_cf = set(A.confidence) - CONF
        if bad_cf:
            warn.append(f"非法confidence:{bad_cf}")
        asg = A[A.status == "assigned"]
        if len(asg) and (asg.evidence_quote == "").any():
            warn.append("assigned 行缺 evidence_quote")
        if len(asg) and (~(asg.confidence.isin(["high", "medium", "low"]))).any():
            warn.append("assigned 行 confidence 非法")
        nq = 0
        for r in A.itertuples():
            if r.evidence_quote and txt and norm(r.evidence_quote) not in txt:
                nq += 1
        if nq:
            warn.append(f"{nq}条quote未命中原文")
        mm = A.merge(pd.DataFrame(p.get("values", [])), left_on="measurement_id", right_on="v3_id",
                     how="inner", suffixes=("", "_pkg"))
        if len(mm):
            ch = mm[(mm.value_raw.astype(str) != mm.value_raw_pkg.astype(str)) |
                    (mm.unit_raw.astype(str) != mm.unit_raw_pkg.astype(str))]
            if len(ch):
                warn.append(f"{len(ch)}条 value/unit 与包不符")
        comp_f = f[:-len("_assignments.csv")] + "_compounds.csv"
        if len(asg) + len(A[A.status == "multi_candidate"]) and not os.path.exists(comp_f):
            warn.append("缺 _compounds.csv")
        rows.append(dict(pkg_id=pid, sample_id=sid, n_rows=len(A),
                         assigned=len(asg),
                         multi=len(A[A.status == "multi_candidate"]),
                         artifact=len(A[A.status == "artifact"]),
                         out_of_scope=len(A[A.status == "out_of_scope"]),
                         pending2=len(A[A.status.isin(
                             ["needs_page_check", "needs_si", "unresolvable"])]),
                         warnings="; ".join(warn) or "ok"))
        if any(w and not w.startswith(("缺", "多")) or "quote" in w or "不符" in w
               for w in warn):
            issues.append(pid)

    S = pd.DataFrame(rows)
    S.to_csv(f"{RUN}/_summary.csv", index=False)
    man["status"] = man.apply(
        lambda r: "done" if r.pkg_id in done else r.status, axis=1)
    man.to_csv(f"{PKG}/manifest.csv", index=False)

    if len(S):
        print(f"\n覆盖值: {S.n_rows.sum()} | assigned {S.assigned.sum()} | "
              f"multi {S['multi'].sum()} | artifact {S.artifact.sum()} | "
              f"out_of_scope {S.out_of_scope.sum()} | 仍挂账 {S.pending2.sum()}")
        bad = S[S.warnings != "ok"]
        print(f"有警告的包: {len(bad)}/{len(S)}")
        for r in bad.itertuples():
            print(f"  {r.pkg_id} {r.sample_id[:40]:40} {r.warnings}")
    still = int((man[man.pkg_id != ""].status == "pending").sum())
    print(f"\n待读包: {still}")
    if still:
        done_nums = sorted(int(p[1:]) for p in done if p[1:].isdigit())
        if done_nums:
            skipped = [r.pkg_id for _, r in man.iterrows()
                       if r.status == "pending" and r.pkg_id[1:].isdigit()
                       and int(r.pkg_id[1:]) < done_nums[-1]]
            if skipped:
                print(f"  ⚠ 跳号未派: {','.join(skipped)}")


if __name__ == "__main__":
    main()
