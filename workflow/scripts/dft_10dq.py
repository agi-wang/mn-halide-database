#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Approximate-DFT 10Dq + covalency from Mn local clusters (pyscf, runs in-sandbox).

For each cluster XYZ in dft_clusters/:
  - UKS (high-spin d5, spin=5) single-point at PBE / def2-SVP (auto-fallback 6-31G* etc.)
  - Extract TWO physically-meaningful descriptors that the ML model is missing:
      dq10_cm  = width of the Mn d-manifold in KS orbital energies
                 = max(E_d) - min(E_d) over the Mn d-character MOs  [cm^-1]
                 (ligand-field splitting: t2g vs eg spread -> 10Dq proxy)
      covalency = 5 - Mn d Mulliken population
                 (electron deficit on Mn d => density delocalized onto ligands
                  => nephelauxetic effect, the missing variable)
  Output: dft_10dq.csv (cod, mn_idx, basis, dq10_cm, covalency, d_pop, n_atoms, scf_ok, note)
  Writes incrementally (append) so the run is resumable and crash-safe.
"""
import os, csv, re, glob, argparse
import numpy as np
from pyscf import gto, dft

SRC = str(__import__("pathlib").Path(__file__).resolve().parents[1] / 'scripts')
CLUSTDIR = os.path.join(SRC, "dft_clusters")
OUT = str(__import__("pathlib").Path(__file__).resolve().parents[1] / '04_models/dft_10dq.csv')
HARTREE_CM = 219474.6313702  # Hartree -> cm^-1

# atomic numbers (cut clusters may contain organic ligands beyond the halides)
_Z = {"H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Ne":10,
      "Na":11,"Mg":12,"Al":13,"Si":14,"P":15,"S":16,"Cl":17,"Ar":18,
      "K":19,"Ca":20,"Sc":21,"Ti":22,"V":23,"Cr":24,"Mn":25,"Fe":26,"Co":27,
      "Ni":28,"Cu":29,"Zn":30,"Ga":31,"Ge":32,"As":33,"Se":34,"Br":35,"Kr":36,
      "Rb":37,"Sr":38,"Y":39,"Zr":40,"Nb":41,"Mo":42,"Tc":43,"Ru":44,"Rh":45,
      "Pd":46,"Ag":47,"Cd":48,"In":49,"Sn":50,"Sb":51,"Te":52,"I":53,"Xe":54}


def set_out(p):
    global OUT
    OUT = p

COLS = ["cod", "mn_idx", "basis", "dq10_cm", "covalency", "d_pop",
        "n_atoms", "scf_ok", "note"]


def build_mol(atoms, chg, spin):
    """Build a valid UKS molecule with a UNIFORM 6-31G* basis (covers Mn, Br, C,
    H, N, O and is ~4x faster than def2-SVP, so the 10Dq proxy is consistent
    across all clusters). Falls back to 6-31G / STO-3G only if 6-31G* fails."""
    bases = ("631g*", "631g", "sto3g")
    grid_level = 1                # coarse grid: fast, fine for a proxy descriptor
    for b in bases:
        try:
            mol = gto.Mole()
            mol.atom = atoms
            mol.charge = chg
            mol.spin = spin
            mol.max_memory = 4000
            mol.basis = b
            mol.build()
            return mol, b, grid_level
        except Exception:
            continue
    raise RuntimeError("no basis available")


def _as2d(a):
    a = np.asarray(a, dtype=float)
    while a.ndim > 2:          # collapse any leading spin/batch dims
        a = a.sum(0)
    return a


def run_one(xyz):
    lines = open(xyz).read().splitlines()
    nat = int(lines[0])
    comment = lines[1]
    m = re.search(r"cod (\S+) Mn#(\d+)", comment)
    cod = m.group(1) if m else os.path.basename(xyz).replace(".xyz", "")
    mn_idx = m.group(2) if m else "?"
    cm = re.search(r"charge (-?\d+)", comment); chg = int(cm.group(1)) if cm else 0
    atoms = []
    for ln in lines[2:2 + nat]:
        p = ln.split()
        atoms.append((p[0], (float(p[1]), float(p[2]), float(p[3]))))
    # --- derive a VALID high-spin Mn state from the actual electron count ---
    # Mn(II) d5 wants 5 unpaired (spin=5, odd Nelec). But cutting covalent
    # organic ligands leaves odd-electron fragments, so the total count can be
    # even -> fall back to spin=4 there. The d-manifold width we extract is a
    # relative ligand-field descriptor either way (only the d-count shifts by 1
    # for dirty covalent cuts); pure-halide clusters keep true d5 (spin=5).
    ztot = sum(_Z.get(a[0], 0) for a in atoms)
    nelec = ztot - chg
    spin = 5 if (nelec % 2 == 1) else 4
    try:
        mol, b, gl = build_mol(atoms, chg, spin)
    except Exception as e:
        return dict(zip(COLS, [cod, mn_idx, "", "", "", "", nat, 0, f"build-fail:{e}"]))
    mf = dft.UKS(mol)
    mf.xc = "pbe"                 # GGA, no exact-exchange -> fast & robust
    mf.grids.level = gl           # coarse grid (level 1) for speed
    mf.conv_tol = 1e-5            # loose: this is a proxy descriptor, not a paper
    # Convergence: open-shell high-spin Mn SCF needs damping. Capped cycles keep
    # the run bounded; stubborn clusters fall back to Newton's 2nd-order method.
    mf.max_cycle = 80
    mf.damp = 0.5
    mf.init_guess = "minao"
    try:
        mf.kernel()
    except Exception:
        pass
    if not getattr(mf, "converged", False):
        # robust fallback: newton (slower but converges hard open-shell cases)
        try:
            mf2 = dft.UKS(mol)
            mf2.xc = "pbe"; mf2.grids.level = gl; mf2.conv_tol = 1e-5
            mf2.max_cycle = 80; mf2.init_guess = "minao"
            mf2 = mf2.newton()
            mf2.kernel()
            if getattr(mf2, "converged", False):
                mf = mf2
        except Exception:
            pass
    if not getattr(mf, "converged", False):
        return dict(zip(COLS, [cod, mn_idx, b, "", "", "", nat, 0, "not-converged"]))
    # Mn 3d AO indices  (pyscf labels: "0 Mn 3dxy" -> token1=element, token2=orbital)
    # NB: def2-SVP also carries 4d polarization on Mn -> must restrict to the 3d shell.
    labels = mol.ao_labels()
    d_idx = [i for i, lb in enumerate(labels)
             if len(lb.split()) >= 3 and lb.split()[1] == "Mn"
             and lb.split()[2].startswith("3d")]
    if len(d_idx) < 5:
        return dict(zip(COLS, [cod, mn_idx, b, "", "", "", nat, 0,
                               f"no-Mn-d({len(d_idx)})"]))
    # --- Mulliken population (alpha+beta summed) -> covalency ---
    dm = _as2d(mf.make_rdm1())
    s = _as2d(mf.get_ovlp())
    pop = np.einsum("ij,ji->i", dm, s)        # per-AO population
    mn_d_pop = float(np.sum(pop[d_idx]))
    covalency = 5.0 - mn_d_pop
    # --- d-manifold KS-energy width -> 10Dq proxy ---
    # pyscf 2.x UKS returns (2, nmo) / (2, nao, nmo) arrays (alpha,beta), not tuples.
    mo_e = np.asarray(mf.mo_energy, dtype=float)
    mo_c = np.asarray(mf.mo_coeff, dtype=float)
    if mo_e.ndim == 2:                         # (spin, nmo) -> alpha channel
        mo_e = mo_e[0]; mo_c = mo_c[0]
    # mo_c now (nao, nmo); for high-spin d5 ALL five alpha 3d orbitals are occupied,
    # so the ligand-field split (10Dq) = energy width of the *occupied* 3d manifold.
    # Restricting to occupied MOs excludes spurious virtual d* antibonding orbitals.
    mo_occ = np.asarray(mf.mo_occ, dtype=float)
    if mo_occ.ndim == 2:
        mo_occ = mo_occ[0]
    dmask = np.zeros(mo_c.shape[0], bool); dmask[d_idx] = True
    w = np.sum(mo_c[dmask] ** 2, axis=0)       # 3d-character weight per alpha MO
    wocc = w * (mo_occ > 0)                      # only occupied 3d character
    order = np.argsort(wocc)[::-1]
    top = order[:5]
    if wocc[top[0]] < 0.10:                      # no real occupied 3d character
        return dict(zip(COLS, [cod, mn_idx, b, "", round(covalency, 3),
                               round(mn_d_pop, 3), nat, 0,
                               f"d-gap-nodef(topw={wocc[top[0]]:.2f})"]))
    gap_h = float(mo_e[top].max() - mo_e[top].min())
    dq10_cm = gap_h * HARTREE_CM
    return dict(zip(COLS, [cod, mn_idx, b, round(dq10_cm, 1),
                           round(covalency, 3), round(mn_d_pop, 3),
                           nat, 1, "ok"]))


def _done(out):
    if not os.path.exists(out):
        return set()
    with open(out) as f:
        r = csv.DictReader(f)
        return {(row["cod"], row["mn_idx"]) for row in r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="pilot: only first N")
    ap.add_argument("--xyz", type=str, default="", help="run a single xyz file")
    ap.add_argument("--out", type=str, default="", help="override output CSV path")
    args = ap.parse_args()
    if args.out:
        set_out(args.out)
    if args.xyz:
        xyzs = [args.xyz]
    else:
        xyzs = sorted(glob.glob(os.path.join(CLUSTDIR, "*.xyz")))
        if args.limit:
            xyzs = xyzs[:args.limit]
    done = _done(OUT)
    write_header = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fout:
        w = csv.DictWriter(fout, fieldnames=COLS)
        if write_header:
            w.writeheader()
        for xyz in xyzs:
            base = os.path.basename(xyz)
            mm = re.search(r"(\d+)_(\d+)\.xyz", base)
            key = (mm.group(1), mm.group(2)) if mm else (base, "?")
            if key in done:
                print("skip (done)", base); continue
            print("running", base, flush=True)
            row = run_one(xyz)
            w.writerow(row); fout.flush()
            print("  ->", row, flush=True)
    # summary
    rows = list(csv.DictReader(open(OUT))) if os.path.exists(OUT) else []
    ok = sum(1 for r in rows if r["scf_ok"] == "1")
    print(f"\n{len(rows)} clusters total, SCF ok={ok}, wrote {OUT}")


if __name__ == "__main__":
    main()
