#!/usr/bin/env python3
"""Follow significant imaginary modes without changing the electronic method."""
import argparse
import json
import shutil

import numpy as np
from ase.io import read,write
from tblite.ase import TBLite

from build_research_matrix import dump
from idem import sha256_file
from run_seven_crystal_physics import OUT,run_xtb


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('structure_id');args=parser.parse_args()
    directory=OUT/args.structure_id
    for attempt in range(1,4):
        result=json.loads((directory/'xtb.json').read_text())
        if result['significant_imaginary_count']==0:
            print(args.structure_id,'no internal mode below -20cm-1',flush=True);return
        if (directory/'dft.json').exists():raise ValueError('Completed DFT exists: geometry replacement needs explicit reconciliation')
        atoms=read(directory/'xtb_optimized.xyz')
        with np.load(directory/'normal_modes.npz',allow_pickle=False) as data:
            mode=data['cartesian_modes'][np.argmin(data['frequencies_cm1'])].copy()
        step=mode*(.15/np.linalg.norm(mode,axis=1).max());positions=atoms.positions.copy()
        atoms.calc=TBLite(method='GFN2-xTB',charge=0,multiplicity=6,spin_polarization=1.,accuracy=.1,
            electronic_temperature=300.,max_iterations=500,verbosity=0)
        candidates=[]
        for sign in [-1,1]:
            atoms.set_positions(positions+sign*step);candidates.append((float(atoms.get_potential_energy()),sign))
        energy,sign=min(candidates);archive=directory/f'saddle_attempt_{attempt}'
        if archive.exists():raise ValueError('Saddle attempt already archived')
        archive.mkdir()
        names=['xtb_optimized.xyz','xtb.json','normal_modes.npz','normal_modes.csv','optimization.log','optimization.traj',
            'optimization_status.json','vibration_cache','pbe0.log','pbe0.chk','pbe0_orbitals.npz']
        for name in names:
            p=directory/name
            if p.exists():shutil.move(str(p),str(archive/name))
        atoms.set_positions(positions+sign*step);write(directory/'xtb_optimized.xyz',atoms)
        write(archive/'restart_displaced.xyz',atoms)
        dump(archive/'restart.json',dict(reason='Significant internal imaginary mode; follow it and reoptimize using unchanged method and force threshold.',
            original_min_frequency_cm1=result['minimum_internal_frequency_cm1'],maximum_atom_displacement_A=.15,
            candidate_energy_eV_and_sign=candidates,chosen_sign=sign,chosen_energy_eV=energy,
            resolver_script_sha256=sha256_file(__file__),starting_xyz_sha256=sha256_file(archive/'restart_displaced.xyz'),
            previous_xtb_json_sha256=sha256_file(archive/'xtb.json'),
            note='Previous DFT initialization stopped before convergence. Archived outputs are excluded from final results; CIF molecular identity and electronic/force settings unchanged.'))
        print(args.structure_id,'following imaginary mode; attempt',attempt,'sign',sign,flush=True)
        run_xtb(args.structure_id)
    if json.loads((directory/'xtb.json').read_text())['significant_imaginary_count']:
        raise RuntimeError('Significant imaginary modes remain after three documented restarts')


if __name__=='__main__':main()
