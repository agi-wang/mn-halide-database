#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parse every CIF in cifs/ and extract crystallographic parameters + article meta.
Outputs cif_parameters.csv and cif_meta.json (used later for verification)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import csv, json, os, re, glob

BASE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '03_curated/mnbr-full-data'))
CIFDIR = os.path.join(PKG, "cifs")
OUT_CSV = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / '01_structures/cif_parameters.csv'))
OUT_JSON = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '01_structures/cif_meta.json')

SINGLE_TAGS = [
    "_chemical_formula_sum", "_chemical_formula_moiety",
    "_chemical_name_mineral", "_chemical_name_common", "_chemical_name_systematic",
    "_symmetry_space_group_name_H-M", "_space_group_name_H-M",
    "_symmetry_space_group_name_Hall", "_space_group_name_Hall",
    "_symmetry_Int_Tables_number", "_space_group_IT_number",
    "_cell_length_a", "_cell_length_b", "_cell_length_c",
    "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma",
    "_cell_volume", "_cell_formula_units_Z",
    "_refine_ls_R_factor_gt", "_refine_ls_R_factor_all",
    "_refine_ls_wR_factor_gt", "_refine_ls_wR_factor_ref",
    "_cod_database_code", "_cod_original_cell_setting",
    "_journal_name_full", "_journal_year", "_journal_volume",
    "_journal_page_first", "_journal_page_last",
    "_publ_section_title",
]


def normalize_formula(s):
    """Return element->count dict from a formula_sum-like string."""
    if not s:
        return {}
    # strip spaces, keep element symbols + digits
    toks = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", s)
    d = {}
    for el, n in toks:
        if not el:
            continue
        try:
            v = float(n) if n else 1.0
        except ValueError:
            v = 1.0
        d[el] = d.get(el, 0.0) + v
    return d


def formula_equal(a, b):
    da, db = normalize_formula(a), normalize_formula(b)
    if set(da) != set(db):
        return False, (da, db)
    for el in da:
        if abs(da[el] - db[el]) > 1e-6:
            return False, (da, db)
    return True, (da, db)


def parse_cif(text):
    """Minimal CIF parser: handles comments, single-line tags, quoted values,
    semicolon-delimited multiline text blocks, and data_ block splits."""
    # remove full-line comments
    lines = []
    for ln in text.split("\n"):
        if ln.startswith("#"):
            continue
        lines.append(ln)
    # join semicolon multiline text blocks into single logical lines
    merged, i, n = [], 0, len(lines)
    while i < n:
        ln = lines[i]
        if ln.startswith(";"):
            # collect until closing ';' on its own line
            buf = [ln[1:].lstrip()]
            i += 1
            while i < n and not lines[i].startswith(";"):
                buf.append(lines[i]); i += 1
            if i < n:
                buf.append(lines[i][1:].lstrip())  # after closing ;
            merged.append(" ".join(buf))
        else:
            merged.append(ln)
        i += 1
    # split into data_ blocks
    blocks = {}
    cur = None
    for ln in merged:
        m = re.match(r"^data_(\S+)", ln)
        if m:
            cur = m.group(1)
            blocks.setdefault(cur, {})
            continue
        if cur is None:
            continue
        if ln.startswith("_"):
            # tag = value
            if " " in ln or "\t" in ln.lstrip("_"):
                parts = ln.split(None, 1)
                tag = parts[0]
                val = parts[1].strip() if len(parts) > 1 else ""
            else:
                tag = ln.strip()
                val = ""
            val = val.strip().strip("'").strip('"')
            # keep first occurrence if duplicated
            if tag not in blocks[cur]:
                blocks[cur][tag] = val
    return blocks


def first_block(blocks):
    # prefer block whose name is the cod id (numeric); else first
    if not blocks:
        return {}
    for k in blocks:
        if re.fullmatch(r"\d+", k):
            return blocks[k]
    return next(iter(blocks.values()))


def main():
    rows = []
    meta = {}
    for path in sorted(glob.glob(os.path.join(CIFDIR, "*.cif"))):
        cod = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        blocks = parse_cif(text)
        b = first_block(blocks)
        get = lambda t: b.get(t, "").strip()

        def num(t):
            v = get(t)
            if not v:
                return None
            v = re.sub(r"\(.*?\)", "", v).strip()
            try:
                return float(v)
            except ValueError:
                return None

        sg = get("_symmetry_space_group_name_H-M") or get("_space_group_name_H-M") or get("_symmetry_space_group_name_Hall") or get("_space_group_name_Hall")
        sgn = get("_symmetry_Int_Tables_number") or get("_space_group_IT_number")
        formula = get("_chemical_formula_sum")
        name = get("_chemical_name_mineral") or get("_chemical_name_common") or get("_chemical_name_systematic")
        r1 = get("_refine_ls_R_factor_gt") or get("_refine_ls_R_factor_all")
        wr = get("_refine_ls_wR_factor_gt")
        cod_hdr = get("_cod_database_code")
        journal = get("_journal_name_full")
        year = get("_journal_year")
        title = get("_publ_section_title")
        meta[cod] = {
            "formula_sum": formula,
            "sg_HM": sg,
            "sg_number": sgn,
            "name": name,
            "cod_header": cod_hdr,
            "journal": journal,
            "year": year,
            "title": title,
            "R1": r1,
            "wR": wr,
            "Z": num("_cell_formula_units_Z"),
            "a": num("_cell_length_a"), "b": num("_cell_length_b"), "c": num("_cell_length_c"),
            "alpha": num("_cell_angle_alpha"), "beta": num("_cell_angle_beta"), "gamma": num("_cell_angle_gamma"),
            "volume": num("_cell_volume"),
        }
        rows.append({
            "cod_id": cod,
            "formula_sum": formula,
            "name_mineral": name,
            "space_group": sg,
            "sg_number": sgn,
            "a": num("_cell_length_a"), "b": num("_cell_length_b"), "c": num("_cell_length_c"),
            "alpha": num("_cell_angle_alpha"), "beta": num("_cell_angle_beta"), "gamma": num("_cell_angle_gamma"),
            "volume": num("_cell_volume"),
            "Z": num("_cell_formula_units_Z"),
            "R1": r1, "wR": wr,
            "cod_header": cod_hdr,
            "journal": journal, "year": year, "title": title,
        })
    with idem.atomic_text(OUT_CSV, encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with idem.atomic_text(OUT_JSON, encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    # quick stats
    nsg = sum(1 for r in rows if r["space_group"])
    nvol = sum(1 for r in rows if r["volume"])
    nname = sum(1 for r in rows if r["name_mineral"])
    print(f"Parsed {len(rows)} CIFs | space_group={nsg} volume={nvol} name={nname}")
    print(f"Wrote {OUT_CSV} and {OUT_JSON}")


if __name__ == "__main__":
    main()
