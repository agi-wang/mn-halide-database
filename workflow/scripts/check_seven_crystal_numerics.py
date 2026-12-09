#!/usr/bin/env python3
"""Check first-shell Hessian sensitivity to the finite-difference step.

This is a numerical convergence calculation, not a unit/integration test.
"""
import json
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')

import numpy as np
from ase.io import read
from tblite.ase import TBLite

from build_research_matrix import ROOT,dump
from idem import sha256_file

OUT=ROOT/'04_models/seven_crystal_physics'


def main():
    records=[]
    for entry in json.loads((OUT/'inputs.json').read_text()):
        sid=entry['structure_id'];directory=OUT/sid
        if not (directory/'xtb.json').exists():raise ValueError('Geometry and full Hessian not complete: '+sid)
        atoms=read(directory/'xtb_optimized.xyz');ref=read(directory/'crystal_molecule.xyz')
        distances=np.linalg.norm(ref.positions-ref.positions[0],axis=1)
        shell=[int(i) for i in [0]+sorted(np.where(atoms.numbers==8)[0],key=lambda i:distances[i])[:2]+np.where(np.isin(atoms.numbers,[17,35,53]))[0].tolist()]
        dofs=np.array([3*i+a for i in shell for a in range(3)])
        atoms.calc=TBLite(method='GFN2-xTB',charge=0,multiplicity=6,spin_polarization=1.,accuracy=.1,electronic_temperature=300.,max_iterations=500,verbosity=0)
        positions=atoms.positions.copy();columns=[]
        for delta in [.01,.005]:
            gradients=[]
            for dof in dofs:
                force=[]
                for sign in [-1,1]:
                    displaced=positions.copy();displaced.ravel()[dof]+=sign*delta;atoms.set_positions(displaced)
                    force.append(atoms.get_forces().ravel())
                gradients.append((force[0]-force[1])/(2*delta))
            columns.append(np.stack(gradients,axis=1))
        a=columns[0][dofs];b=columns[1][dofs];a=(a+a.T)/2;b=(b+b.T)/2
        with np.load(directory/'normal_modes.npz',allow_pickle=False) as data:original=data['hessian_eV_A2'][np.ix_(dofs,dofs)]
        path=directory/'first_shell_difference_check.npz'
        np.savez_compressed(path,atom_indices=shell,dof_indices=dofs,H_columns_delta_001=columns[0],H_columns_delta_0005=columns[1],
            positions_A=positions,atomic_numbers=atoms.numbers,optimized_xyz_sha256=sha256_file(directory/'xtb_optimized.xyz'))
        record=dict(structure_id=sid,reference_delta_A=.01,comparison_delta_A=.005,
            first_shell_atom_indices=shell,max_local_element_change_eV_A2=float(np.max(abs(a-b))),
            local_relative_frobenius_change=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
            reproduced_original_local_max_abs_error_eV_A2=float(np.max(abs(a-original))),
            optimized_xyz_sha256=sha256_file(directory/'xtb_optimized.xyz'),full_hessian_sha256=sha256_file(directory/'normal_modes.npz'),
            raw_check_sha256=sha256_file(path))
        records.append(record);print(sid,'local Hessian relative change',record['local_relative_frobenius_change'],flush=True)
    dump(OUT/'finite_difference_quality.json',dict(calculations=records,
        execution_script_sha256=sha256_file(__file__),method='Same neutral sextet spin-polarized GFN2-xTB settings as full Hessian; 60 additional gradients per molecule.',
        scope='Only the Mn+2O+2X 15x15 local block; does not establish convergence of every ligand torsion or remove existing negative normal modes.'))


if __name__=='__main__':main()
