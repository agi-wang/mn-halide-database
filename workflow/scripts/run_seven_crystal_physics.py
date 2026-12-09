#!/usr/bin/env python3
"""Run source-tracked molecular spin-polarized xTB modes and PBE0 single points."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')

import numpy as np
from scipy.linalg import eigh, null_space
from ase import units
from ase.io import read,write
from ase.optimize import BFGS
from ase.vibrations import Vibrations
from tblite.ase import TBLite

from build_research_matrix import ROOT, dump
from idem import sha256_file

OUT = ROOT/'04_models/seven_crystal_physics'


def provenance(sid,stage):
    directory = OUT/sid
    paths = [directory/'input.json',OUT/'protocol.json',directory/('crystal_molecule.xyz' if stage=='xtb' else 'xtb_optimized.xyz')]
    if stage=='dft':paths.append(directory/'xtb.json')
    fingerprint = {str(p.relative_to(ROOT)):sha256_file(p) for p in paths}
    return dict(input_sha256=fingerprint,execution_script_sha256=sha256_file(__file__),
        versions={p:importlib.metadata.version(p) for p in ['pyscf','tblite','ase','numpy','scipy']})


def geometry_report(reference,atoms):
    z = atoms.numbers;mn = int(np.where(z==25)[0][0]);positions = atoms.positions
    distances = np.linalg.norm(positions-positions[mn],axis=1)
    donors = [int(i) for i,n in enumerate(z) if n in [8,17,35,53] and distances[i]<3.5]
    donors = sorted(donors,key=lambda i:distances[i])[:4]
    ref = reference.positions;heavy = z>1
    a = positions[heavy]-positions[heavy].mean(0);b = ref[heavy]-ref[heavy].mean(0)
    u,_,v = np.linalg.svd(a.T@b);rotation = u@np.diag([1,1,np.linalg.det(u@v)])@v
    return dict(mn_neighbor_indices=donors,mn_distances_A={str(i):float(distances[i]) for i in donors},
        mn_O_mean_A=float(np.mean([distances[i] for i in donors if z[i]==8])),
        mn_X_mean_A=float(np.mean([distances[i] for i in donors if z[i] in [17,35,53]])),
        heavy_atom_rmsd_to_CIF_A=float(np.sqrt(np.mean(np.sum((a@rotation-b)**2,axis=1)))))


def run_xtb(sid):
    directory = OUT/sid;prov = provenance(sid,'xtb');result_path = directory/'xtb.json'
    if result_path.exists():
        old = json.loads(result_path.read_text())
        if old.get('status')=='completed' and old['input_sha256']==prov['input_sha256']:
            print(sid,'xTB reused',flush=True);return
    start = time.time();atoms = read(directory/'crystal_molecule.xyz');reference = atoms.copy()
    if (directory/'xtb_optimized.xyz').exists():atoms = read(directory/'xtb_optimized.xyz')
    atoms.calc = TBLite(method='GFN2-xTB',charge=0,multiplicity=6,spin_polarization=1.,accuracy=.1,
        electronic_temperature=300.,max_iterations=500,verbosity=0)
    opt = BFGS(atoms,logfile=str(directory/'optimization.log'),trajectory=str(directory/'optimization.traj'),maxstep=.1)
    converged = bool(opt.run(fmax=.005,steps=1500));write(directory/'xtb_optimized.xyz',atoms)
    forces = atoms.get_forces();fmax = float(np.linalg.norm(forces,axis=1).max())
    dump(directory/'optimization_status.json',dict(converged=converged,fmax_eV_A=fmax,steps=opt.nsteps,elapsed_s=time.time()-start))
    if not converged:raise RuntimeError('Geometry not converged; harmonic modes not approved')
    vibration = Vibrations(atoms,name=str(directory/'vibration_cache'),delta=.01,nfree=2)
    vibration.run();vibration.read()
    hessian = vibration.get_vibrations().get_hessian_2d()
    masses = atoms.get_masses();sqrt_m = np.repeat(np.sqrt(masses),3)
    weighted = hessian/np.outer(sqrt_m,sqrt_m)
    center = np.average(atoms.positions,axis=0,weights=masses);r = atoms.positions-center
    rigid = []
    for axis in np.eye(3):
        rigid.append((np.sqrt(masses)[:,None]*np.tile(axis,(len(atoms),1))).ravel())
        rigid.append((np.sqrt(masses)[:,None]*np.cross(np.tile(axis,(len(atoms),1)),r)).ravel())
    rigid = np.stack(rigid,axis=1);basis = null_space(rigid.T)
    eigenvalues,eigenvectors = eigh(basis.T@weighted@basis)
    # Same energy conversion as ASE VibrationsData; signed internal frequencies.
    factor = units._hbar*1e10/np.sqrt(units._e*units._amu)/units.invcm
    frequencies = np.sign(eigenvalues)*np.sqrt(np.abs(eigenvalues))*factor
    mass_modes = (basis@eigenvectors).T.reshape((-1,len(atoms),3))
    cart_modes = mass_modes/np.sqrt(masses)[None,:,None]
    participation = np.sum(mass_modes**2,axis=2)
    np.savez_compressed(directory/'normal_modes.npz',hessian_eV_A2=hessian,frequencies_cm1=frequencies,
        mass_weighted_modes=mass_modes,cartesian_modes=cart_modes,masses_amu=masses,atomic_numbers=atoms.numbers,
        positions_A=atoms.positions,rigid_basis=rigid)
    import pandas as pd
    frame = pd.DataFrame(dict(mode=np.arange(1,len(frequencies)+1),frequency_cm1=frequencies,
        mn_mass_weighted_participation=participation[:,atoms.numbers==25].sum(1),
        halide_mass_weighted_participation=participation[:,np.isin(atoms.numbers,[17,35,53])].sum(1)))
    frame.to_csv(directory/'normal_modes.csv',index=False)
    result = dict(**prov,status='completed',method='spin-polarized GFN2-xTB, neutral sextet, gas-phase molecule',
        optimizer_converged=converged,optimization_steps=opt.nsteps,fmax_eV_A=fmax,n_atoms=len(atoms),n_internal_modes=len(frequencies),
        significant_imaginary_count=int(sum(frequencies < -20)),all_negative_internal_count=int(sum(frequencies < 0)),
        minimum_internal_frequency_cm1=float(frequencies.min()),soft_mode_count_0_100_cm1=int(sum((frequencies>0)&(frequencies<100))),
        total_energy_eV=float(atoms.get_potential_energy()),mulliken_charges_e=atoms.get_charges().tolist(),
        geometry=geometry_report(reference,atoms),elapsed_s=time.time()-start,
        output_sha256={p.name:sha256_file(p) for p in [directory/'xtb_optimized.xyz',directory/'normal_modes.npz',directory/'normal_modes.csv',directory/'optimization_status.json']},
        note='All 3N-6 internal modes retained. Negative modes flagged, not deleted; frequencies are molecular harmonic modes, not crystal phonons. Electronic smearing 300K is not a measured sample temperature.')
    dump(result_path,result);print(sid,'xTB complete',round(result['elapsed_s'],1),'s; imaginary <-20:',result['significant_imaginary_count'],flush=True)


def localized_mn_guess(mf,directory):
    """An initial determinant, not a constraint on the final UKS solution."""
    mol=mf.mol;overlap=mf.get_ovlp();sval,svec=eigh(overlap)
    root=(svec*np.sqrt(sval))@svec.T;inverse=(svec/np.sqrt(sval))@svec.T
    initial=mf.get_init_guess(key='minao')
    total=root@(initial[0]+initial[1])@root;total*=mol.nelectron/np.trace(total)
    indices=[i for i,(atom,symbol,orbital,component) in enumerate(mol.ao_labels(fmt=False)) if atom==0 and orbital.endswith('d')]
    spin=np.zeros_like(total);block=total[np.ix_(indices,indices)]
    spin[np.ix_(indices,indices)]=5*block/np.trace(block)
    density=[];coeff=[]
    for sign,nocc in zip([1,-1],mol.nelec):
        _,vectors=eigh((total+sign*spin)/2);occupied=vectors[:,-nocc:]
        coeff.append(inverse@occupied);density.append(inverse@occupied@occupied.T@inverse)
    population=[root@d@root for d in density];local_spin=(population[0]-population[1]).diagonal()
    mn_end=mol.aoslice_by_atom()[0,3]
    initial_S2=8.75+mol.nelec[1]-np.linalg.norm(coeff[0].T@overlap@coeff[1])**2
    metadata=dict(method='Project a MINAO total density onto a localized Mn-d spin-polarized initial determinant; no final local-spin or charge constraint.',
        Mn_initial_lowdin_spin=float(local_spin[:mn_end].sum()),total_initial_spin=float(local_spin.sum()),initial_S2=float(initial_S2))
    np.savez_compressed(directory/'initial_density.npz',density_matrix=density,overlap=overlap,mn_d_ao_indices=indices,
        positions_Bohr=mol.atom_coords(),atomic_numbers=[mol.atom_charge(i)+mol.atom_nelec_core(i) for i in range(mol.natm)])
    return np.array(density),metadata


def run_dft(sid):
    from pyscf import gto,dft,lib
    directory = OUT/sid;prov = provenance(sid,'dft');result_path = directory/'dft.json'
    restart=(directory/'scf_restart.json').exists()
    if restart:
        for path in [directory/'scf_restart.json',directory/'scf_attempt_1/pbe0.chk']:
            prov['input_sha256'][str(path.relative_to(ROOT))]=sha256_file(path)
    if result_path.exists():
        old = json.loads(result_path.read_text())
        if old.get('status')=='completed' and old['input_sha256']==prov['input_sha256']:
            print(sid,'DFT reused',flush=True);return
    start = time.time();lib.num_threads(int(os.environ.get('OMP_NUM_THREADS','2')))
    atoms = read(directory/'xtb_optimized.xyz')
    mol = gto.M(atom=[(s,p.tolist()) for s,p in zip(atoms.symbols,atoms.positions)],charge=0,spin=5,
        basis='def2-SVP',ecp={'I':'def2-SVP'} if 'I' in atoms.symbols else {},max_memory=6000,
        verbose=4,output=str(directory/'pbe0.log'))
    mf = dft.UKS(mol).density_fit(auxbasis='def2-universal-jkfit')
    mf.xc='PBE0';mf.grids.level=1;mf.conv_tol=1e-4;mf.conv_tol_grad=.02;mf.max_cycle=80
    mf.damp=.5;mf.diis_start_cycle=6;mf.level_shift=.5
    mf.chkfile=str(directory/'preconditioning.chk')
    seed_dm,initialization=localized_mn_guess(mf,directory)
    mol.stdout.write('\nSTAGE: numerical preconditioning only; localized Mn sextet guess, grid1, damp0.5, CDIIS starts cycle6, level_shift0.5Eh\n');mol.stdout.flush()
    pre_energy=mf.kernel(dm0=seed_dm);pre_converged=bool(mf.converged)
    pre_gradient=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
    phases=[dict(stage='preconditioning_not_final_result',grid_level=1,damping=.5,diis_start_cycle=6,
        level_shift_Eh=.5,solver='CDIIS',energy_tolerance_Eh=1e-4,gradient_tolerance=.02,converged=pre_converged,
        final_gradient=pre_gradient,energy_Eh=float(pre_energy),max_cycles=80)]
    if not pre_converged and pre_gradient>.2:raise RuntimeError('Preconditioning remains far from self consistency; no final result accepted')
    dm0=mf.make_rdm1();integrals=mf.with_df
    mf=dft.UKS(mol).density_fit(auxbasis='def2-universal-jkfit');mf.with_df=integrals
    mf.xc='PBE0';mf.grids.level=3;mf.conv_tol=1e-8;mf.max_cycle=150;mf.damp=.2;mf.level_shift=.2
    mf.chkfile=str(directory/'pbe0.chk')
    mol.stdout.write('\nSTAGE: final comparable calculation; grid3 PBE0/def2-SVP, tolerance1e-8Eh\n');mol.stdout.flush()
    energy=mf.kernel(dm0=dm0)
    phases.append(dict(stage='final_result',grid_level=3,solver='CDIIS',energy_tolerance_Eh=1e-8,max_cycles=150,converged=bool(mf.converged)))
    if not mf.converged:raise RuntimeError('PBE0 SCF did not converge; no fallback basis or spin substituted')
    dm=mf.make_rdm1();overlap=mf.get_ovlp();fock=mf.get_fock(dm=dm)
    sval,svec=eigh(overlap);sqrt_s=(svec*np.sqrt(sval))@svec.T
    lowdin_dm=np.array([sqrt_s@d@sqrt_s for d in dm]);slices=mol.aoslice_by_atom()[:,2:]
    populations=lowdin_dm.sum(0).diagonal();spinpop=(lowdin_dm[0]-lowdin_dm[1]).diagonal()
    charges=[];spins=[]
    for a,(left,right) in enumerate(slices):
        charges.append(float(mol.atom_charge(a)-populations[left:right].sum()));spins.append(float(spinpop[left:right].sum()))
    labels=mol.ao_labels(fmt=False);d_indices=[i for i,(a,shell,orbital,component) in enumerate(labels) if a==0 and orbital=='3d']
    if len(d_indices)!=5:raise ValueError('Expected exactly five Mn 3d AO functions')
    ix=np.ix_(d_indices,d_indices);dd=overlap[ix]
    local_eigenvalues=[eigh(fock[spin][ix],dd,eigvals_only=True) for spin in [0,1]]
    average_d=eigh((fock[0][ix]+fock[1][ix])*.5,dd,eigvals_only=True)
    frontier=[]
    for spin in [0,1]:
        occupied=np.where(mf.mo_occ[spin]>.5)[0];virtual=np.where(mf.mo_occ[spin]<.5)[0]
        homo=int(occupied[-1]);lumo=int(virtual[0]);transformed=sqrt_s@mf.mo_coeff[spin]
        records={}
        for name,index in [('homo',homo),('lumo',lumo)]:
            weights=transformed[:,index]**2
            per_atom=[float(weights[left:right].sum()) for left,right in slices]
            records[name]=dict(index=index,energy_eV=float(mf.mo_energy[spin,index]*units.Hartree),
                mn_weight=per_atom[0],halide_weight=sum(v for v,z in zip(per_atom,atoms.numbers) if z in [17,35,53]),per_atom_weights=per_atom)
        frontier.append(dict(spin='alpha' if spin==0 else 'beta',KS_gap_eV=float((mf.mo_energy[spin,lumo]-mf.mo_energy[spin,homo])*units.Hartree),**records))
    spin_square,multiplicity=mf.spin_square()
    np.savez_compressed(directory/'pbe0_orbitals.npz',mo_energy_Eh=mf.mo_energy,mo_occ=mf.mo_occ,mo_coeff=mf.mo_coeff,
        overlap=overlap,density_matrix=dm,fock=fock,lowdin_atomic_charges=charges,lowdin_atomic_spins=spins,
        mn_3d_ao_indices=d_indices,mn_local_fock_eigenvalues_spinavg_Eh=average_d)
    result=dict(**prov,status='completed',method='density-fitted UKS PBE0/def2-SVP, gas phase',n_atoms=len(atoms),n_ao=mol.nao_nr(),
        charge=mol.charge,spin_2S=mol.spin,nelectron=mol.nelectron,scf_converged=bool(mf.converged),energy_Eh=float(energy),
        scf_algorithm='localized_Mn_sextet_CDIIS',scf_numerical_phases=phases,initialization=initialization,
        S2=float(spin_square),expected_S2=8.75,effective_multiplicity=float(multiplicity),lowdin_atomic_charges_e=charges,lowdin_atomic_spins_e=spins,
        mn_local_fock_d_span_spinavg_eV=float(np.ptp(average_d)*units.Hartree),
        mn_local_fock_d_span_alpha_eV=float(np.ptp(local_eigenvalues[0])*units.Hartree),
        mn_local_fock_d_span_beta_eV=float(np.ptp(local_eigenvalues[1])*units.Hartree),
        frontier=frontier,dipole_Debye=mf.dip_moment(unit='Debye',verbose=0).tolist(),elapsed_s=time.time()-start,
        scalar_ecp_core_electrons={str(i):int(mol.atom_nelec_core(i)) for i in range(mol.natm) if mol.atom_nelec_core(i)},
        note='Mn local d-Fock spectrum is a basis-dependent ground-state descriptor, not 10Dq. KS gaps are not optical transitions. No SOC or excited-state decay/radiative-rate calculation.',
        output_sha256={p.name:sha256_file(p) for p in [directory/'pbe0.log',directory/'pbe0.chk',directory/'pbe0_orbitals.npz',directory/'initial_density.npz']})
    dump(result_path,result);mol.stdout.close();print(sid,'DFT complete',round(time.time()-start,1),'s; S2',round(float(spin_square),4),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('structure_id');parser.add_argument('--stage',choices=['xtb','dft','all'],default='all');args=parser.parse_args()
    if args.structure_id not in {r['structure_id'] for r in json.loads((OUT/'inputs.json').read_text())}:raise ValueError('Structure not in reviewed seven')
    stage=args.stage
    try:
        if stage in ['xtb','all']:run_xtb(args.structure_id)
        if stage in ['dft','all']:run_dft(args.structure_id)
    except Exception as error:
        dump(OUT/args.structure_id/(stage+'_failure.json'),dict(status='failed',error=repr(error),execution_script_sha256=sha256_file(__file__)))
        raise


if __name__ == '__main__':main()
