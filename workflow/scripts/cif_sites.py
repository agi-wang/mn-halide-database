#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cif_sites.py — per-Mn-site coordination details, the authoritative way.

Two lessons learned the hard way:
  1. counting neighbours within a distance cutoff counts *disorder alternatives*
     (partial-occupancy sites) as separate ligands -> CN of 14/62.
  2. the CIF already contains what §10.2 asks for: author-reported
     `_geom_bond_atom_site_label_*` + `_geom_bond_distance` and
     `_geom_angle_*`.  Use those first; fall back to an occupancy-aware,
     covalent-radius neighbour search only when they are absent.

Also reports whether Mn is *directly* halide-coordinated, which separates real
Mn-halide emitters from Mn complexes that merely sit in a halide salt.
"""
import os, re
from statistics import mean as _mean

ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu
Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd
Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U
Np Pu Am Cm Bk Cf Es Fm Md No Lr""".split())
_ELEM_RE = re.compile(r"^([A-Za-z]{1,2})")


def element_of_label(lbl):
    """标签 -> 元素符号。修 COD 全大写标签（MN1 / BR2 / CL3）被误判为 M / B / C 的问题。"""
    m = _ELEM_RE.match((lbl or "").strip())
    if not m:
        return ""
    tok = m.group(1)
    for n in (2, 1):
        if len(tok) >= n:
            c = tok[:n].capitalize()
            if c in ELEMENTS:
                return c
    return tok[:1].upper()
COV = {"Mn": 1.61, "O": 0.66, "N": 0.71, "Cl": 1.02, "Br": 1.20, "I": 1.39,
       "C": 0.76, "S": 1.05, "P": 1.07, "F": 0.57, "H": 0.31, "Na": 1.66,
       "K": 2.03, "Cs": 2.44, "Zn": 1.22, "Cd": 1.44, "Pb": 1.46, "Tl": 1.48,
       "Cu": 1.32, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Ag": 1.45, "Sb": 1.40}
HAL = ("Cl", "Br", "I", "F")
BOND_TOL = 1.30


def _loops(text):
    """yield (header_tags, rows) for every loop_ block"""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j = i + 1
            tags = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                tags.append(lines[j].strip().split()[0].lower())
                j += 1
            rows = []
            while j < len(lines):
                s = lines[j].strip()
                if s == "" or s == "loop_" or s.startswith("_") or s.startswith("#"):
                    break
                if s.startswith(";"):
                    j += 1
                    while j < len(lines) and not lines[j].strip().startswith(";"):
                        j += 1
                    j += 1
                    continue
                rows.append(s.split())
                j += 1
            if tags and rows:
                yield tags, rows
            i = j
        else:
            i += 1


def parse_occupancy(text):
    occ = {}
    for tags, rows in _loops(text):
        if "_atom_site_label" in tags and "_atom_site_occupancy" in tags:
            il, io = tags.index("_atom_site_label"), tags.index("_atom_site_occupancy")
            for r in rows:
                if len(r) > max(il, io):
                    try:
                        occ[r[il]] = float(r[io])
                    except Exception:
                        occ[r[il]] = 1.0
    return occ


def parse_geom(text):
    """author-reported bonds and angles -> dicts"""
    bonds, angles = [], []
    for tags, rows in _loops(text):
        if "_geom_bond_distance" in tags:
            i1 = tags.index("_geom_bond_atom_site_label_1")
            i2 = tags.index("_geom_bond_atom_site_label_2")
            idd = tags.index("_geom_bond_distance")
            for r in rows:
                if len(r) <= max(i1, i2, idd):
                    continue
                try:
                    d = float(re.sub(r"\(.*\)", "", r[idd]))
                except Exception:
                    continue
                bonds.append((r[i1], r[i2], d))
        if "_geom_angle" in tags:
            i1 = tags.index("_geom_angle_atom_site_label_1")
            i2 = tags.index("_geom_angle_atom_site_label_2")
            i3 = tags.index("_geom_angle_atom_site_label_3")
            iv = tags.index("_geom_angle")
            for r in rows:
                if len(r) <= max(i1, i2, i3, iv):
                    continue
                try:
                    v = float(re.sub(r"\(.*\)", "", r[iv]))
                except Exception:
                    continue
                angles.append((r[i1], r[i2], r[i3], v))
    return bonds, angles


def mn_sites_from_cif(text):
    """list of per-Mn-site dicts; [] when nothing usable"""
    occ = parse_occupancy(text)
    bonds, angles = parse_geom(text)
    mn_labels = {l for l in occ if element_of_label(l) == "Mn"}
    if not mn_labels:                      # no occupancy loop -> sniff from bonds
        mn_labels = {a for a, b, d in bonds if element_of_label(a) == "Mn"}
        mn_labels |= {b for a, b, d in bonds if element_of_label(b) == "Mn"}
    if not mn_labels:
        return []

    sites = []
    for ml in sorted(mn_labels):
        bl, ang = [], []
        for a, b, d in bonds:
            if a == ml and b != ml:
                bl.append((element_of_label(b), b, d))
            elif b == ml and a != ml:
                bl.append((element_of_label(a), a, d))
        for a, c, e, v in angles:
            if c == ml:
                ang.append((element_of_label(a), element_of_label(e), v))

        # keep only bonds that are chemically plausible for Mn (kills disorder junk)
        good = []
        for el, lbl, d in bl:
            r_mn = COV.get("Mn", 1.61)
            r_x = COV.get(el)
            if r_x is None:
                continue
            if d <= (r_mn + r_x) * BOND_TOL:
                o = occ.get(lbl, 1.0)
                if o >= 0.5:               # ignore partial-occupancy alternatives
                    good.append((el, lbl, d))
        if not good:
            continue
        ds = [d for _, _, d in good]
        els = [e for e, _, _ in good]
        hal = [e for e in els if e in HAL]
        cn = len(good)
        geo = ("tetrahedral" if cn == 4 else
               "square_planar" if cn == 4 and ang and _mean([v for _, _, v in ang]) > 140 else
               "octahedral" if cn == 6 else
               "trigonal_bipyramidal" if cn == 5 else
               "linear" if cn == 2 else
               "trigonal_planar" if cn == 3 else f"other_cn{cn}")
        ang_vals = [v for _, _, v in ang]
        sites.append(dict(
            mn_label=ml, cn=cn, geometry=geo,
            ligand_elements="/".join(sorted(set(els))),
            direct_halide=("/".join(sorted(set(hal))) if hal else ""),
            halide_cn=len(hal),
            bond_lengths_A=";".join(f"{x:g}" for x in sorted(ds)),
            mean_bond_A=round(float(_mean(ds)), 3),
            min_bond_A=round(float(min(ds)), 3),
            max_bond_A=round(float(max(ds)), 3),
            x_mn_x_angles_deg=";".join(f"{x:g}" for x in sorted(ang_vals)[:16]),
            mean_angle_deg=(round(float(_mean(ang_vals)), 1) if ang_vals else ""),
            n_disorder_alternatives=len(bl) - len(good),
            source="CIF _geom_bond/_geom_angle (author-reported)",
        ))
    return sites
