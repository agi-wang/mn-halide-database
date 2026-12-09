#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 of the approximate-DFT 10Dq pipeline: cut a Mn local coordination
cluster out of each COD CIF, ready for a single-point DFT (pyscf here, or ORCA/
VASP/QE on a cluster). Cluster = Mn + all atoms within R_CLUSTER of that Mn.

Charge/spin model (Mn(II) d5 high-spin, approximate):
  mult  = 6   (high-spin d5)
  charge = 2 - n_halide_in_cluster   (halides Br/Cl/I counted -1, N/O/S/P neutral)
This is a RELATIVE descriptor across structures, not an absolute ligand-field
fit; absolute charge is approximate but the d-orbital SPLITTING it yields is
robust to that and is what feeds the emission model.

Output: dft_clusters/<cod>_<mn>.xyz  +  clusters_manifest.csv
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import idem
import os, re, csv, pickle
import numpy as np

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
CIF_DIR = os.path.join(str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'apps/viewer'), "cifs")
GRAPHS = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/gnn_graphs.pkl')
OUTDIR = os.path.join(SRC, "dft_clusters")
R_CLUSTER = 4.6  # Angstrom, first coordination shell + a little

from compute_descriptors import expand

HALIDE = {"Br", "Cl", "I", "F"}


def family_of(g):
    s = {m.group(1) for m in re.finditer(r"([A-Z][a-z]?)", g.get("formula") or "")
         if m.group(1) in ("Br", "Cl", "I", "F")}
    return next(iter(s)) if len(s) == 1 else ("mixed" if s else "none")


def main():
    with open(GRAPHS, "rb") as f:
        graphs = [g for g in pickle.load(f)["graphs"] if g["n_atoms"] <= 500]
    br = [g for g in graphs if family_of(g) == "Br"]
    # target: Br structures that already carry a label (training set we want to
    # break the ceiling on). Optionally extend to top candidates later.
    target = [g for g in br if (g.get("emission_nm") is not None
                                 or g.get("plqy") is not None)]
    os.makedirs(OUTDIR, exist_ok=True)
    man = []
    for g in target:
        cod = str(g["cod"])
        cif = os.path.join(CIF_DIR, cod + ".cif")
        if not os.path.exists(cif):
            print("skip (no cif):", cod); continue
        res = expand(cif)
        if res is None:
            print("skip (expand fail):", cod); continue
        elems, carts = res
        carts = np.array(carts, float)
        mn_idx = [i for i, e in enumerate(elems) if e == "Mn"]
        if not mn_idx:
            continue
        # pick the Mn with the most neighbors in shell (most likely emitter)
        best = None; best_n = -1
        for mi in mn_idx:
            d = np.linalg.norm(carts - carts[mi], axis=1)
            nb = [i for i in range(len(elems)) if i != mi and d[i] <= R_CLUSTER]
            if len(nb) > best_n:
                best_n = len(nb); best = (mi, nb)
        mi, nb = best
        sel = [mi] + nb
        ce = [elems[i] for i in sel]
        cc = carts[sel]
        n_hal = sum(1 for e in ce[1:] if e in HALIDE)
        charge = 2 - n_hal
        mult = 6
        xyz = os.path.join(OUTDIR, f"{cod}_{mi}.xyz")
        with idem.atomic_text(xyz) as f:
            f.write(f"{len(ce)}\n")
            f.write(f"cod {cod} Mn#{mi} charge {charge} mult {mult}\n")
            for e, (x, y, z) in zip(ce, cc):
                f.write(f"{e:>2} {x:12.6f} {y:12.6f} {z:12.6f}\n")
        man.append({"cod": cod, "mn_idx": mi, "n_atoms": len(ce),
                    "charge": charge, "mult": mult,
                    "n_halide": n_hal, "xyz": os.path.basename(xyz),
                    "formula": g.get("formula")})
        print(f"{cod}: cluster {len(ce)} atoms, charge={charge}, mult={mult}, "
              f"n_lig={best_n}")
    with idem.atomic_text(os.path.join(OUTDIR, "clusters_manifest.csv"), newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cod", "mn_idx", "n_atoms", "charge",
                                         "mult", "n_halide", "xyz", "formula"])
        w.writeheader()
        for r in man:
            w.writerow(r)
    print(f"\nwrote {len(man)} clusters to {OUTDIR}")


if __name__ == "__main__":
    main()
