#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""pdf_to_text.py — turn newly fetched PDFs into 02_extracted/pdf_text/*.txt.

convert_new_oa.py shells out to poppler's pdftotext, which is not installed on
this machine.  PyMuPDF gives the same plain-text stream in-process, so that is
what we use here.  Page text is joined with a blank line, which keeps the
double-column interleaving pattern the downstream quote checks expect.

Usage:  python scripts/pdf_to_text.py [--limit N] [--overwrite]
"""
import argparse
import glob
import os
import sys

WS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '')
LIT = os.path.join(WS, "00_raw/literature")
TXT = os.path.join(WS, "02_extracted/pdf_text")

try:
    import pymupdf
except ImportError:  # pragma: no cover
    import fitz as pymupdf


def convert(pdf, out):
    """One page = one block terminated by \\f, matching poppler's pdftotext.

    The form feed matters downstream: 02_extracted/values_long.csv derives its
    `page` column by counting \\f, and the read-through evidence locator relies
    on it.  Empty pages are kept as bare \\f so page numbers stay aligned.
    """
    doc = pymupdf.open(pdf)
    parts = []
    for page in doc:
        parts.append((page.get_text("text") or "").rstrip())
    doc.close()
    text = "".join(p + "\f" for p in parts)
    if len(text.encode("utf-8")) < 200:
        return 0
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, out)
    return len(text)


def is_usable(out: str, src_mtime: float, src_pages: int | None = None) -> bool:
    """已有 txt 能否直接用：存在、非空、不比 PDF 旧、分页符没丢。

    convert() 对每一页（含单页文档）都会追加 \\f，所以正文里没有 \\f 就说明是
    早期版本产物 —— 页码下游全靠它，必须重转。此判断只读 txt，不打开 PDF。
    """
    if not os.path.exists(out):
        return False
    st = os.stat(out)
    if st.st_size < 200:
        return False
    if st.st_mtime + 1 < src_mtime:      # PDF 更新过 → 重转
        return False
    with open(out, errors="ignore") as fh:
        return "\f" in fh.read()


def main():
    ap = argparse.ArgumentParser(description="PDF → txt（幂等：已转且未变的跳过）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="全部重转")
    ap.add_argument("--fix-pagebreaks", action="store_true",
                    help="兼容旧参数；缺分页符现在默认就会重转")
    ap.add_argument("--recheck", action="store_true",
                    help="逐篇核对既有 txt 是否可用（默认也做，此参数仅为显式声明）")
    a = ap.parse_args()

    os.makedirs(TXT, exist_ok=True)
    pdfs = sorted(glob.glob(os.path.join(LIT, "*.pdf")))
    todo, broken = [], 0
    for p in pdfs:
        out = os.path.join(TXT, os.path.basename(p)[:-4] + ".txt")
        if a.overwrite:
            todo.append(p)
            continue
        if os.path.exists(out):
            if is_usable(out, os.path.getmtime(p)):
                continue
            broken += 1
        todo.append(p)
    if a.limit:
        todo = todo[:a.limit]
    have = len(pdfs) - len(todo)
    print(f"PDFs {len(pdfs)} | 可复用 {have} | 需转换 {len(todo)}（其中重转 {broken}）", flush=True)

    ok = fail = empty = 0
    for k, p in enumerate(todo, 1):
        out = os.path.join(TXT, os.path.basename(p)[:-4] + ".txt")
        try:
            n = convert(p, out)
            if n:
                ok += 1
            else:
                empty += 1
                if os.path.exists(out):
                    os.remove(out)
        except Exception as e:
            fail += 1
            print(f"  ERR {os.path.basename(p)[:50]}: {str(e)[:70]}", flush=True)
        if k % 25 == 0:
            print(f"  {k}/{len(todo)} ok={ok} empty={empty} err={fail}", flush=True)

    print(f"\nDONE converted={ok} empty={empty} errors={fail}")
    print(f"txt total now: {len(glob.glob(os.path.join(TXT, '*.txt')))}")


if __name__ == "__main__":
    main()
