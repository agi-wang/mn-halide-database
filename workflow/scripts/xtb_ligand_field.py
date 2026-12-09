#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xTB ligand-field engine: real d-orbital splitting for Mn(II) halide clusters.

Why this exists
---------------
The semi-empirical design model (scripts/design_530_540.py) needs a value of
the ligand-field strength Delta.  Until now Delta came from the literature /
spectrochemical series.  This script replaces that guess with an actual
electronic-structure calculation: GFN2-xTB (Grimme), geometry optimisation,
then the Mn d-manifold is identified from the Molden file and Delta is read
off as the energy gap between the occupied d groups.

What it does
------------
1. Builds ideal [MnX4]2- (Td) and [MnX6]4- (Oh) clusters using bond lengths
   measured from the CIFs in this repo (01_structures/mn_sites.csv).
2. Runs `xtb --gfn 2 --opt --molden` with implicit solvation.
3. Parses the Molden file: basis-function ownership from [GTO], then for every
   MO the Mn-d weight = sum(c_i^2) over the five Mn d functions.
4. Takes the five d-dominated MOs, splits them into the lower (e / t2g) and
   upper (t2 / eg) group, and reports
        Delta_t  = E(t2) - E(e)      (tetrahedral)
        Delta_o  = E(eg) - E(t2g)    (octahedral)
   in eV and cm-1.
5. Writes 04_models/xtb_d_splitting.csv

Caveats, stated up front
------------------------
* GFN2-xTB is a semi-empirical Hamiltonian, not DFT.  Absolute Delta values are
  underestimated (typically 30-50 %); the *ordering and trends* across halide
  and coordination number are what this script is for.  A single scale factor is
  calibrated against the repo's own emission medians in synth_generate.py.
* The clusters are isolated polyhedra, not periodic solids.  Cation effects
  enter only through the bond length we feed in, not through the lattice.
"""
from __future__ import annotations

import os
import re
import csv
import math
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XTB_HOME = os.path.join(ROOT, "04_models", "xtb", "xtb-6.7.1", "bin")
XTB = os.path.join(XTB_HOME, "xtb.exe")
OUT = os.path.join(ROOT, "04_models")
HA_TO_CM = 219474.63

# Ideal polyhedron directions
TETRA = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
OCTA = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


# ----------------------------------------------------------------- geometry
def build_xyz(halide: str, cn: int, bond: float, path: str) -> None:
    """Ideal polyhedron, Mn at the origin."""
    dirs = TETRA if cn == 4 else OCTA
    # scale so that |Mn-X| == bond
    lines = [str(1 + len(dirs)), f"Mn{halide}{cn}"]
    lines.append("Mn 0.0 0.0 0.0")
    for d in dirs:
        n = math.sqrt(sum(c * c for c in d))
        lines.append(f"{halide} {d[0]/n*bond:.6f} {d[1]/n*bond:.6f} {d[2]/n*bond:.6f}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ molden
def basis_owner(molden_text: str):
    """Return a list: basis function index (1-based) -> (atom_index, shell)."""
    gto = molden_text.split("[GTO]")[1].split("[MO]")[0]
    comp = {"s": 1, "p": 3, "d": 5, "f": 7, "g": 9}
    owner, cur, i = [], None, 0
    lines = [l.rstrip() for l in gto.splitlines()]
    while i < len(lines):
        s = lines[i].strip()
        m = re.match(r"^(\d+)\s+0$", s)
        if m:
            cur = int(m.group(1))
            i += 1
            continue
        m = re.match(r"^([spdfg])\s+(\d+)\s+", s)
        if m:
            sh, nprim = m.group(1), int(m.group(2))
            owner += [(cur, sh)] * comp[sh]
            i += 1 + nprim          # skip the primitive lines
            continue
        i += 1
    return owner


def parse_mos(molden_text: str):
    """[(energy_Ha, occ, spin, d_weight_fraction)] for every MO."""
    owner = basis_owner(molden_text)
    d_idx = {k + 1 for k, (atom, sh) in enumerate(owner) if atom == 1 and sh == "d"}
    recs = []
    for blk in molden_text.split("[MO]")[1].split("Ene=")[1:]:
        ene = float(blk.split()[0])
        mo = re.search(r"Occup=\s*([-\d.]+)", blk)
        sp = re.search(r"Spin=\s*(\w+)", blk)
        if not mo:
            continue
        occ = float(mo.group(1))
        spin = sp.group(1) if sp else "Alpha"
        co = {}
        for line in blk.splitlines():
            p = line.split()
            if len(p) == 2 and p[0].isdigit():
                co[int(p[0])] = float(p[1])
        if not co:
            continue
        tot = sum(v * v for v in co.values())
        dw = sum(v * v for k, v in co.items() if k in d_idx)
        recs.append((ene, occ, spin, dw / tot if tot > 0 else 0.0))
    return recs


def d_splitting(recs, cn: int):
    """Delta from the five d-dominated MOs.

    Tetrahedral: lower group has 2 (e), upper has 3 (t2).
    Octahedral:  lower group has 3 (t2g), upper has 2 (eg).
    """
    d_mos = sorted([r for r in recs if r[3] >= 0.45], key=lambda r: r[0])
    if len(d_mos) < 4:
        return None
    n_lo = 3 if cn == 6 else 2
    # If more than five survive, keep the five most d-like
    if len(d_mos) > 5:
        d_mos = sorted(sorted(d_mos, key=lambda r: -r[3])[:5])
    lo = d_mos[:n_lo]
    hi = d_mos[n_lo:]
    e_lo = float(np.mean([r[0] for r in lo]))
    e_hi = float(np.mean([r[0] for r in hi]))
    d_e = e_hi - e_lo                      # Hartree
    return dict(n_d=len(d_mos),
                e_lo_eV=e_lo * 27.2114, e_hi_eV=e_hi * 27.2114,
                delta_eV=d_e * 27.2114,
                delta_cm=d_e * HA_TO_CM,
                d_weight_mean=float(np.mean([r[3] for r in d_mos])),
                occupations=[r[1] for r in d_mos])


# --------------------------------------------------------------------- run
def run_xtb(halide: str, cn: int, bond: float, charge: int, uhf: int,
            solvent: str | None = None, opt: bool = True) -> dict:
    work = tempfile.mkdtemp(prefix=f"xtb_{halide}{cn}_")
    try:
        xyz = os.path.join(work, "mol.xyz")
        build_xyz(halide, cn, bond, xyz)
        cmd = [XTB, "mol.xyz", "--gfn", "2", "--chrg", str(charge),
               "--uhf", str(uhf), "--molden", "--norestart"]
        if opt:
            cmd.append("--opt")
        if solvent:
            cmd += ["--alpb", solvent]
        env = dict(os.environ, PATH=XTB_HOME + os.pathsep + os.environ.get("PATH", ""))
        p = subprocess.run(cmd, cwd=work, capture_output=True, text=True,
                           timeout=900, env=env)
        mpath = os.path.join(work, "molden.input")
        if not os.path.exists(mpath):
            return dict(ok=False, error=f"no molden (rc={p.returncode})",
                        log=p.stdout[-1500:] + p.stderr[-800:])
        txt = open(mpath, encoding="utf-8", errors="ignore").read()
        recs = parse_mos(txt)
        sp = d_splitting(recs, cn)
        if sp is None:
            return dict(ok=False, error="d manifold not found", n_mo=len(recs))
        # optimised bond length
        optxyz = os.path.join(work, "xtbopt.xyz")
        bond_opt = None
        energy = None
        if os.path.exists(optxyz):
            ls = open(optxyz, encoding="utf-8", errors="ignore").read().split("\n")
            try:
                n = int(ls[0])
                atoms = [l.split() for l in ls[2:2 + n]]
                c = np.array([[float(x) for x in a[1:4]] for a in atoms])
                bond_opt = float(np.mean(np.linalg.norm(c[1:] - c[0], axis=1)))
            except Exception:
                pass
        m = re.search(r"TOTAL ENERGY\s+([-\d.]+)\s+Eh", p.stdout)
        if m:
            energy = float(m.group(1))
        sp.update(ok=True, energy_Eh=energy, bond_in=bond, bond_opt=bond_opt,
                  halide=halide, cn=cn, charge=charge, uhf=uhf,
                  solvent=solvent or "-")
        return sp
    except subprocess.TimeoutExpired:
        return dict(ok=False, error="timeout")
    finally:
        shutil.rmtree(work, ignore_errors=True)


def measured_bonds():
    """Median Mn-X bond length per (cn, halide) straight from the CIF layer."""
    import pandas as pd
    p = os.path.join(ROOT, "01_structures", "mn_sites.csv")
    s = pd.read_csv(p, low_memory=False)
    out = {}
    for cn in (4, 6):
        for x in ("Cl", "Br", "I"):
            sub = s[(s.cn == cn) & (s.ligand_elements.astype(str) == x)]
            if len(sub) >= 5:
                out[(cn, x)] = float(sub.mean_bond_A.median())
    # sensible fallbacks (Shannon-like ionic radii sums)
    fb = {(4, "Cl"): 2.36, (4, "Br"): 2.48, (4, "I"): 2.68,
          (6, "Cl"): 2.50, (6, "Br"): 2.66, (6, "I"): 2.86}
    for k, v in fb.items():
        out.setdefault(k, v)
    return out


def main():
    if not os.path.exists(XTB):
        print(f"xtb not found at {XTB}; skipping (no crash).")
        return 0
    bonds = measured_bonds()
    rows = []
    print("xTB GFN2 ligand-field scan")
    print(f"{'system':>14s} {'bond_in':>8s} {'bond_opt':>9s} {'d%':>5s} "
          f"{'Delta(eV)':>10s} {'Delta(cm-1)':>12s}")
    for cn, chg, uhf in ((4, -2, 5), (6, -4, 5)):
        for x in ("Cl", "Br", "I"):
            b = bonds[(cn, x)]
            r = run_xtb(x, cn, b, chg, uhf, solvent="water")
            if not r.get("ok"):
                print(f"{x}{cn:<12d} FAIL {r.get('error')}")
                continue
            print(f"{'[Mn'+x+str(cn)+']':>14s} {b:8.3f} {r['bond_opt']:9.3f} "
                  f"{100*r['d_weight_mean']:5.1f} {r['delta_eV']:10.3f} "
                  f"{r['delta_cm']:12.0f}")
            rows.append(dict(system=f"[Mn{x}{cn}]",
                             cn=cn, halide=x, bond_in_A=round(b, 3),
                             bond_opt_A=round(r["bond_opt"], 3) if r["bond_opt"] else "",
                             n_d_mos=r["n_d"], d_weight=round(r["d_weight_mean"], 3),
                             occupations=";".join(f"{o:g}" for o in r["occupations"]),
                             delta_eV=round(r["delta_eV"], 4),
                             delta_cm=round(r["delta_cm"], 1),
                             total_energy_Eh=round(r["energy_Eh"], 6) if r["energy_Eh"] else "",
                             charge=chg, uhf=uhf, solvent="water"))
    # --- bond-length scaling law: single points, Do NOT optimise (an
    #     optimisation would relax the strain back and erase the effect).
    print("\nbond-length scaling (single point, no relaxation)")
    print(f"{'system':>14s} {'bond':>7s} {'Delta(cm-1)':>12s} {'ln(Delta)':>10s}")
    scale_rows = []
    for k in (0.90, 0.94, 1.00, 1.06, 1.12):
        b = bonds[(4, "Br")] * k
        r = run_xtb("Br", 4, b, -2, 5, solvent="water", opt=False)
        if not r.get("ok"):
            print(f"{'k='+format(k,'.2f'):>14s} FAIL {r.get('error')}")
            continue
        print(f"{'MnBr4 k='+format(k,'.2f'):>14s} {b:7.3f} {r['delta_cm']:12.0f} "
              f"{math.log(r['delta_cm']):10.4f}")
        scale_rows.append((b, r["delta_cm"]))
        rows.append(dict(system=f"[MnBr4]@k={k:.2f}", cn=4, halide="Br",
                         bond_in_A=round(b, 3), bond_opt_A="",
                         n_d_mos=r["n_d"], d_weight=round(r["d_weight_mean"], 3),
                         occupations=";".join(f"{o:g}" for o in r["occupations"]),
                         delta_eV=round(r["delta_eV"], 4), delta_cm=round(r["delta_cm"], 1),
                         total_energy_Eh="", charge=-2, uhf=5, solvent="water"))
    if len(scale_rows) >= 3:
        rr = np.array(scale_rows)
        slope, icpt = np.polyfit(np.log(rr[:, 0]), np.log(rr[:, 1]), 1)
        print(f"  fitted Delta ~ r^({slope:+.2f})   (point-charge / AOM predicts -5)")
        print(f"  r^2 = {np.corrcoef(np.log(rr[:,0]), np.log(rr[:,1]))[0,1]**2:.4f}")

    # --- does the 4/9 * r^-5 relation hold between our cn4 and cn6 numbers?
    def get(sysobj):
        for r in rows:
            if r["system"] == sysobj:
                return r
        return None
    c4, c6 = get("[MnCl4]"), get("[MnCl6]")
    b4, b6 = get("[MnBr4]"), get("[MnBr6]")
    if c4 and c6 and c4.get("bond_opt_A") and c6.get("bond_opt_A"):
        d_pred = c4["delta_cm"] * (9.0 / 4.0) * (float(c4["bond_opt_A"]) / float(c6["bond_opt_A"])) ** 5
        print(f"\nDelta_o(cn6) from Delta_t(cn4) x 9/4 x r^-5  (chloride)")
        print(f"  Delta_t(cn4)                    = {c4['delta_cm']:8.0f} cm-1")
        print(f"  predicted Delta_o(cn6) from it  = {d_pred:8.0f} cm-1")
        print(f"  computed  Delta_o(cn6)          = {c6['delta_cm']:8.0f} cm-1")
        print(f"  discrepancy                     = {100*(d_pred-c6['delta_cm'])/c6['delta_cm']:+6.1f} %")
    if b4 and b6 and b4.get("bond_opt_A") and b6.get("bond_opt_A"):
        d_pred = b4["delta_cm"] * (9.0 / 4.0) * (float(b4["bond_opt_A"]) / float(b6["bond_opt_A"])) ** 5
        print(f"  same for bromide: predicted {d_pred:.0f} vs computed {b6['delta_cm']:.0f} "
              f"({100*(d_pred-b6['delta_cm'])/b6['delta_cm']:+.1f} %)")

    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, "xtb_d_splitting.csv")
    if rows:
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n-> {dst}  ({len(rows)} rows)")
    return len(rows)


if __name__ == "__main__":
    main()
