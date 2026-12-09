#!/usr/bin/env python3
"""Numerical finite-difference sensitivity of Mn shell and substituted bond."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import json
import numpy as np
from ase.io import read
from tblite.ase import TBLite
from build_research_matrix import dump
from idem import sha256_file
from run_green_pair_physics import OUT, OLD, IDS


def main():
    records = []
    destination = OUT / 'numerics'; destination.mkdir(exist_ok=True)
    for cid in IDS:
        meta = json.loads((OUT / cid / 'input.json').read_text())
        edit = meta['atom_edit']
        for name, directory in [(meta['parent_structure_id'], OLD / meta['parent_structure_id']), (cid, OUT / cid)]:
            atoms = read(directory / 'xtb_optimized.xyz')
            x = json.loads((directory / 'xtb.json').read_text())
            selected = sorted(set([0] + x['geometry']['mn_neighbor_indices'] + [edit['atom_index'], edit['bonded_carbon_index']]))
            dofs = np.array([3*i+a for i in selected for a in range(3)])
            atoms.calc = TBLite(method='GFN2-xTB', charge=0, multiplicity=6, spin_polarization=1.,
                accuracy=.1, electronic_temperature=300., max_iterations=500, verbosity=0)
            positions = atoms.positions.copy(); columns = []
            for delta in [.01, .005]:
                differences = []
                for dof in dofs:
                    forces = []
                    for sign in [-1, 1]:
                        shifted = positions.copy(); shifted.ravel()[dof] += sign * delta
                        atoms.positions = shifted; forces.append(atoms.get_forces().ravel())
                    differences.append((forces[0]-forces[1]) / (2*delta))
                columns.append(np.stack(differences, axis=1))
            local = [(a[dofs]+a[dofs].T)/2 for a in columns]
            with np.load(directory / 'normal_modes.npz', allow_pickle=False) as modes:
                original = modes['hessian_eV_A2'][np.ix_(dofs, dofs)]
            target = destination / (name + '.npz')
            np.savez_compressed(target, atom_indices=selected, dof_indices=dofs,
                H_columns_delta_001=columns[0], H_columns_delta_0005=columns[1],
                positions_A=positions, atomic_numbers=atoms.numbers)
            records.append(dict(calculation_id=name, source_directory=str(directory),
                selected_atom_indices=selected, delta_A=[.01, .005],
                relative_local_frobenius_change=float(np.linalg.norm(local[0]-local[1])/np.linalg.norm(local[0])),
                local_max_abs_change_eV_A2=float(np.max(abs(local[0]-local[1]))),
                reproduced_original_max_abs_error_eV_A2=float(np.max(abs(local[0]-original))),
                optimized_xyz_sha256=sha256_file(directory/'xtb_optimized.xyz'),
                full_hessian_sha256=sha256_file(directory/'normal_modes.npz'), raw_sha256=sha256_file(target)))
            print(name, records[-1]['relative_local_frobenius_change'], flush=True)
    dump(OUT/'finite_difference_quality.json', dict(calculations=records,
        execution_script_sha256=sha256_file(__file__),
        scope='Mn+2O+2X and the C-H/F bond local Hessian block only. Does not certify all torsion modes or crystal stability.'))


if __name__ == '__main__': main()
