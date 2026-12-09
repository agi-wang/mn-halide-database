#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Legacy CIF text helpers used by collection, descriptors and rendering.

The command now delegates to build_crystal_ml_dataset.py. It no longer generates
old catalog labels, a top-30 element vocabulary, or gnn_graphs.pkl.
Existing historical graph/model artifacts remain available for provenance.
"""
import re
import numpy as np
import sympy

# element -> atomic number
ELEMENT_Z = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Ne": 10, "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17,
    "Ar": 18, "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25,
    "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33,
    "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41,
    "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49,
    "Sn": 50, "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57,
    "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65,
    "Dy": 66, "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71, "Hf": 72, "Ta": 73,
    "W": 74, "Re": 75, "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Tl": 81,
    "Pb": 82, "Bi": 83, "Po": 84, "At": 85, "Rn": 86,
}

_x, _y, _z = sympy.symbols("x y z")


def fnum(s):
    """Parse a CIF numeric token, stripping (std-dev) and stray chars."""
    if s is None:
        return float("nan")
    s = str(s).strip().strip("'\"")
    # remove trailing (esd) like 10.234(5) or 1.23(0)
    s = re.sub(r"\([^)]*\)", "", s)
    s = s.replace("(", "").replace(")", "")
    if s in ("", ".", "-", "+"):
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _norm_expr(s):
    """Normalize a symmetry-component string for sympy (handle '1/2 x' etc.)."""
    s = s.replace(" ", "")
    s = re.sub(r"(\d)([xyz])", r"\1*\2", s)   # 1x -> 1*x
    s = re.sub(r"(\))([xyz])", r"\1*\2", s)   # )x -> )*x
    s = re.sub(r"([xyz])\(", r"\1*(", s)       # x( -> x*(
    return s


def symop_to_func(s):
    """Parse one symmetry op string into a function (x,y,z) -> (nx,ny,nz)."""
    comps = [c.strip() for c in s.split(",") if c.strip()]
    if len(comps) != 3:
        return None
    try:
        exprs = [sympy.sympify(_norm_expr(c), locals={"x": _x, "y": _y, "z": _z})
                 for c in comps]
    except Exception:
        return None
    def f(vx, vy, vz):
        subs = {_x: vx, _y: vy, _z: vz}
        return (float(exprs[0].subs(subs)), float(exprs[1].subs(subs)),
                float(exprs[2].subs(subs)))
    return f


def frac_to_cart(a, b, c, al, be, ga):
    """Return 3x3 Cartesian basis (columns = a,b,c vectors)."""
    al = np.radians(al); be = np.radians(be); ga = np.radians(ga)
    v = np.array([
        [a, b * np.cos(ga), c * np.cos(be)],
        [0, b * np.sin(ga), c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)],
        [0, 0, c * np.sqrt(1 - np.cos(al) ** 2 - np.cos(be) ** 2 - np.cos(ga) ** 2
                          + 2 * np.cos(al) * np.cos(be) * np.cos(ga)) / np.sin(ga)],
    ])
    return v


def element_of(label, type_symbol):
    s = (type_symbol or "").strip() or (label or "").strip()
    s = re.sub(r"[\s'\"]", "", s)
    # strip digits and decoration
    m = re.match(r"([A-Z][a-z]?)", s)
    if m:
        sym = m.group(1)
        if sym in ELEMENT_Z:
            return sym
    # try first two chars
    for L in (2, 1):
        cand = s[:L]
        if cand in ELEMENT_Z:
            return cand
    return "X"


def parse_cif(text):
    """Minimal CIF parser: cell, symops, atom sites."""
    lines = text.splitlines()
    cell = {}
    symops = []
    sites = []
    i = 0
    n = len(lines)
    # single tags
    single = {}
    # gather loops
    loop_tags = []
    in_loop = False
    mode = None  # 'sym' or 'atom' or None
    j = 0
    # First pass: collect single _ tags and find loops
    while j < n:
        line = lines[j].strip()
        if line.startswith("loop_"):
            loop_tags = []
            in_loop = True
            j += 1
            # read tag lines
            while j < n and lines[j].strip().startswith("_"):
                loop_tags.append(lines[j].strip())
                j += 1
            # now read data rows until blank / next tag / data_
            if "_symmetry_equiv_pos_as_xyz" in loop_tags or "_space_group_symop_operation_xyz" in loop_tags:
                while j < n:
                    ln = lines[j].strip()
                    if ln == "" or ln.startswith("_") or ln.startswith("data_") or ln.startswith("loop_"):
                        break
                    val = ln.strip().strip("'\"")
                    if val:
                        symops.append(val)
                    j += 1
                continue
            elif "_atom_site_label" in loop_tags:
                idx = {t: p for p, t in enumerate(loop_tags)}
                while j < n:
                    ln = lines[j].strip()
                    if ln == "" or ln.startswith("_") or ln.startswith("data_") or ln.startswith("loop_"):
                        break
                    parts = ln.split()
                    # map by position
                    d = {}
                    for t, p in idx.items():
                        if p < len(parts):
                            d[t] = parts[p].strip("'\"")
                    if "_atom_site_label" in d:
                        try:
                            fx = fnum(d.get("_atom_site_fract_x"))
                            fy = fnum(d.get("_atom_site_fract_y"))
                            fz = fnum(d.get("_atom_site_fract_z"))
                        except ValueError:
                            fx = fy = fz = float("nan")
                        sites.append({
                            "label": d.get("_atom_site_label"),
                            "type": d.get("_atom_site_type_symbol"),
                            "x": fx, "y": fy, "z": fz,
                        })
                    j += 1
                continue
            else:
                # unknown loop, skip rows
                while j < n:
                    ln = lines[j].strip()
                    if ln == "" or ln.startswith("_") or ln.startswith("data_") or ln.startswith("loop_"):
                        break
                    j += 1
                continue
        elif line.startswith("_"):
            # single tag: _name value (value may be on next line)
            if " " in line:
                kk, vv = line.split(None, 1)
            else:
                kk = line; vv = ""
            if vv == "" and j + 1 < n and not lines[j + 1].strip().startswith("_"):
                vv = lines[j + 1].strip().strip("'\"")
                j += 1
            single[kk] = vv.strip().strip("'\"")
            j += 1
        else:
            j += 1

    # cell
    try:
        cell["a"] = fnum(single.get("_cell_length_a"))
        cell["b"] = fnum(single.get("_cell_length_b"))
        cell["c"] = fnum(single.get("_cell_length_c"))
        cell["al"] = fnum(single.get("_cell_angle_alpha", "90"))
        cell["be"] = fnum(single.get("_cell_angle_beta", "90"))
        cell["ga"] = fnum(single.get("_cell_angle_gamma", "90"))
    except (ValueError, TypeError):
        pass
    return cell, symops, sites


def main():
    import subprocess
    import sys
    from pathlib import Path
    subprocess.run(['uv','run',str(Path(__file__).with_name('build_crystal_ml_dataset.py')),
                    *sys.argv[1:]],check=True)


if __name__ == '__main__':
    main()
