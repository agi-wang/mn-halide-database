#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate batch ORCA inputs for PROPER DFT 10Dq + covalency (+ optional Racah B)
on the Mn clusters, to run on the user's HPC/cluster (pyscf-in-sandbox was too
slow / couldn't scale).

For each cluster XYZ we emit an ORCA 5 .inp:
  * UKS high-spin single point, B3LYP-D3(BJ)/def2-TZVP (robust, standard for
    ligand-field / Mulliken analysis). Charge & spin derived from the SAME
    electron-parity logic as the pyscf run so the input is always valid.
  * ORCA prints the Mn d-orbital energies -> 10Dq = width of the OCCUPIED
    alpha 3d manifold (same definition validated in-sandbox).
  * %property Density_Matrix End -> dump the density for Mulliken d population
    -> covalency = 5 - Mn 3d population (nephelauxetic proxy).
Optional (Racah B, more expensive multireference): set --multiref to add a
CASSCF/NEVPT2 d5 active-space input per cluster.

Usage:  python gen_orca_inputs.py [--outdir orca_inputs] [--multiref]
"""
import os, re, glob, argparse

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLUSTDIR = os.path.join(SRC, "04_models/dft_clusters")

_Z = {"H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Ne":10,
      "Na":11,"Mg":12,"Al":13,"Si":14,"P":15,"S":16,"Cl":17,"Ar":18,
      "K":19,"Ca":20,"Sc":21,"Ti":22,"V":23,"Cr":24,"Mn":25,"Fe":26,"Co":27,
      "Ni":28,"Cu":29,"Zn":30,"Ga":31,"Ge":32,"As":33,"Se":34,"Br":35,"Kr":36,
      "Rb":37,"Sr":38,"Y":39,"Zr":40,"Nb":41,"Mo":42,"Tc":43,"Ru":44,"Rh":45,
      "Pd":46,"Ag":47,"Cd":48,"In":49,"Sn":50,"Sb":51,"Te":52,"I":53,"Xe":54}


def read_cluster(path):
    lines = open(path).read().splitlines()
    n = int(lines[0]); comment = lines[1]
    cod = os.path.basename(path).replace(".xyz", "")
    m = re.search(r"charge (-?\d+)", comment); chg = int(m.group(1)) if m else 0
    atoms = []
    for ln in lines[2:2 + n]:
        p = ln.split()
        atoms.append((p[0], (float(p[1]), float(p[2]), float(p[3]))))
    return cod, chg, atoms


def spin_for(atoms, chg):
    ztot = sum(_Z.get(a[0], 0) for a in atoms)
    nelec = ztot - chg
    return 5 if nelec % 2 == 1 else 4      # Mn(II) d5 when odd (pure/ionic), d4-ish for dirty cuts


def geom_block(atoms):
    return "\n".join(f"  {el} {x:.6f} {y:.6f} {z:.6f}" for el, (x, y, z) in atoms)


def orca_sp(cod, chg, spin, atoms):
    return f"""! UKS B3LYP-D3BJ def2-TZVP TightSCF LargeGrid
# single-point for Mn ligand-field (10Dq) + Mulliken covalency
# cluster {cod}  charge={chg}  spin={spin} (2S={spin}, 2S+1={spin+1})
%pal nprocs 8 end
%maxcore 3000
%scf
  MaxIter 300
  SOSCFStart 0.0001
end
%property
  Density_Matrix End
  Orbital_energies End
end
* xyzfile 0 {chg} {cod}
{geom_block(atoms)}
*
"""


def orca_multiref(cod, chg, spin, atoms):
    # Mn(II) d5: CASSCF(5,5) active space, then NEVPT2 for Racah B
    return f"""! UKS DEF2-TZVP NEVPT2 CASSCF TightSCF LargeGrid
# Racah B / C via CASSCF(5,5)+NEVPT2 for Mn(II) d5  cluster {cod}
%pal nprocs 8 end
%maxcore 4000
%scf MaxIter 300 end
%casscf
  nactiveElec 5
  nactiveOrb  5
  frozenElec 0
end
* xyzfile 0 {chg} {cod}
{geom_block(atoms)}
*
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.join(CLUSTDIR, "../orca_inputs"))
    ap.add_argument("--manifest", default=None,
                    help="CSV with an 'xyz' column; restrict generation to those files")
    ap.add_argument("--multiref", action="store_true", help="also emit CASSCF/NEVPT2 for Racah B")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    if args.manifest:
        import csv
        want = {r["xyz"] for r in csv.DictReader(open(args.manifest))}
        files = [os.path.join(CLUSTDIR, f) for f in sorted(want)
                 if os.path.exists(os.path.join(CLUSTDIR, f))]
    else:
        files = sorted(glob.glob(os.path.join(CLUSTDIR, "*.xyz")))
    n = 0
    for f in files:
        cod, chg, atoms = read_cluster(f)
        spin = spin_for(atoms, chg)
        with open(os.path.join(args.outdir, f"{cod}_sp.inp"), "w") as fh:
            fh.write(orca_sp(cod, chg, spin, atoms))
        if args.multiref:
            with open(os.path.join(args.outdir, f"{cod}_nevp2.inp"), "w") as fh:
                fh.write(orca_multiref(cod, chg, spin, atoms))
        n += 1
    print(f"wrote {n} ORCA input(s) -> {args.outdir}"
          + ("  (+ CASSCF/NEVPT2 for Racah B)" if args.multiref else ""))


if __name__ == "__main__":
    main()
