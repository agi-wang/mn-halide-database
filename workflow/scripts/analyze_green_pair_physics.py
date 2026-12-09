#!/usr/bin/env python3
"""Source-preserving comparisons of two fluorinated molecules and their mothers."""
import itertools
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from ase.io import read
from ase import units
from analyze_seven_crystal_physics import bond_properties, projected_modes
from build_research_matrix import ROOT, dump
from idem import sha256_file
from run_green_pair_physics import OUT, OLD, DESIGN, IDS

FEATURES = ROOT / '03_features/green_pair_physics.csv'


def rmsd(a, b, mask):
    x=a[mask]-a[mask].mean(0); y=b[mask]-b[mask].mean(0)
    u,_,v=np.linalg.svd(x.T@y); rotation=u@np.diag([1,1,np.linalg.det(u@v)])@v
    return float(np.sqrt(np.mean(np.sum((x@rotation-y)**2,axis=1))))


def describe(name, directory, edit, parent, is_parent):
    x=json.loads((directory/'xtb.json').read_text()); d=json.loads((directory/'dft.json').read_text())
    atoms=read(directory/'xtb_optimized.xyz'); z=atoms.numbers; p=atoms.positions
    donors=x['geometry']['mn_neighbor_indices']; oxygen=[i for i in donors if z[i]==8]
    halides=[i for i in donors if z[i] in [17,35,53]]
    with np.load(directory/'normal_modes.npz',allow_pickle=False) as data:
        h=data['hessian_eV_A2']; f=data['frequencies_cm1']; modes=data['cartesian_modes']; masses=data['masses_amu']
    bx,wx=bond_properties(h,f,modes,p,0,halides); bo,wo=bond_properties(h,f,modes,p,0,oxygen)
    site=edit['atom_index']; carbon=edit['bonded_carbon_index']
    bs,ws=bond_properties(h,f,modes,p,carbon,[site])
    vectors=p[donors]-p[0]; vectors/=np.linalg.norm(vectors,axis=1)[:,None]
    angles=[float(np.degrees(np.arccos(np.clip(np.dot(a,b),-1,1)))) for a,b in itertools.combinations(vectors,2)]
    positive=f>20
    shell=sorted(np.argsort(np.linalg.norm(p-p[0],axis=1))[1:5].tolist())
    a=d['frontier'][0]; b=d['frontier'][1]
    row=dict(calculation_id=name,parent_structure_id=parent,role='experimental_parent_computed' if is_parent else 'designed_candidate_computed',
        value_kind='project_computation',result_reused=is_parent,directory=str(directory.relative_to(ROOT)),
        n_atoms=len(atoms),n_internal_modes=len(f),charge=0,multiplicity=6,
        method='DF-UKS PBE0/def2-SVP // spin-polarized GFN2-xTB; xTB molecular harmonic Hessian',
        environment='isolated_gas_phase_complete_molecule',optimizer_converged=x['optimizer_converged'],
        fmax_eV_A=x['fmax_eV_A'],scf_converged=d['scf_converged'],S2=d['S2'],
        n_negative_internal=int(sum(f<0)),n_imaginary_below_minus20=int(sum(f < -20)),minimum_internal_frequency_cm1=float(min(f)),
        n_positive_modes_0_100=int(sum((f>0)&(f<100))),
        first_shell_atom_indices_json=json.dumps(sorted(donors)),same_first_shell=shell==sorted(donors) and len(oxygen)==2 and len(halides)==2,
        MnO_mean_A=x['geometry']['mn_O_mean_A'],MnX_mean_A=x['geometry']['mn_X_mean_A'],
        angle_variance_sum_over5_deg2=float(sum((np.array(angles)-109.47)**2)/5),tau4=float((360-sum(sorted(angles)[-2:]))/141),
        mn_lowdin_charge_e=d['lowdin_atomic_charges_e'][0],mn_lowdin_spin_e=d['lowdin_atomic_spins_e'][0],
        mn_local_d_Fock_span_eV=d['mn_local_fock_d_span_spinavg_eV'],KS_gap_alpha_eV=a['KS_gap_eV'],KS_gap_beta_eV=b['KS_gap_eV'],
        alpha_HOMO_eV=a['homo']['energy_eV'],alpha_LUMO_eV=a['lumo']['energy_eV'],
        beta_HOMO_eV=b['homo']['energy_eV'],beta_LUMO_eV=b['lumo']['energy_eV'],
        dipole_magnitude_Debye=float(np.linalg.norm(d['dipole_Debye'])),
        MnX_clamped_curvature_eV_A2=bx['curvature_mean_eV_A2'],MnO_clamped_curvature_eV_A2=bo['curvature_mean_eV_A2'],
        MnX_projected_centroid_cm1=bx['projected_centroid_cm1'],MnO_projected_centroid_cm1=bo['projected_centroid_cm1'],
        MnX_bandlimited_bond_rms_298K_A=bx['bandlimited_bond_rms_A'],MnO_bandlimited_bond_rms_298K_A=bo['bandlimited_bond_rms_A'],
        changed_site_index=site,bonded_carbon_index=carbon,changed_site_element=atoms[site].symbol,
        changed_site_bond_length_A=float(np.linalg.norm(p[site]-p[carbon])),
        changed_site_clamped_curvature_eV_A2=bs['curvature_mean_eV_A2'],
        changed_site_stretch_centroid_cm1=bs['projected_centroid_cm1'],
        changed_site_largest_stretch_projection_frequency_cm1=float(f[np.where(positive)[0][np.argmax(ws[positive])]]),
        changed_site_bandlimited_bond_rms_298K_A=bs['bandlimited_bond_rms_A'],
        pbe0_total_energy_Eh=d['energy_Eh'],xtb_total_energy_eV=x['total_energy_eV'],
        predicted_emission_nm='',predicted_plqy_pct='',predicted_fwhm_nm='',predicted_lifetime_s='',
        optical_prediction_status='not_calculated_no_excited_states_SOC_or_rates',
        local_minimum_status='soft_negative_modes_present' if any(f<0) else 'no_negative_internal_modes_in_this_harmonic_calculation')
    for spin, frontier in zip(['alpha','beta'], d['frontier']):
        for orbital in ['homo','lumo']:
            r=frontier[orbital]
            row[f'{spin}_{orbital}_Mn_weight']=r['mn_weight']; row[f'{spin}_{orbital}_X_weight']=r['halide_weight']
            row[f'{spin}_{orbital}_ligand_weight']=1-r['mn_weight']-r['halide_weight']
            row[f'{spin}_{orbital}_edited_site_weight']=r['per_atom_weights'][site]
    row['qualified_provisional_ground_state_comparison']=bool(row['same_first_shell'] and x['optimizer_converged'] and d['scf_converged'] and not any(f < -20) and abs(d['S2']-8.75)<.5)
    if not is_parent:
        mass_counterfactual=masses.copy();mass_counterfactual[site]=1.008
        cf,cm=projected_modes(h,mass_counterfactual,p)
        prop,_=bond_properties(h,cf,cm,p,carbon,[site])
        row['same_F_potential_H_site_mass_centroid_cm1']=prop['projected_centroid_cm1']
    else: row['same_F_potential_H_site_mass_centroid_cm1']=''
    mode_rows=[dict(calculation_id=name,mode=i+1,frequency_cm1=float(v),MnX_stretch_projection_per_amu=float(wx[i]),
        MnO_stretch_projection_per_amu=float(wo[i]),changed_site_stretch_projection_per_amu=float(ws[i])) for i,v in enumerate(f)]
    return row,mode_rows


def main():
    numerical=json.loads((OUT/'finite_difference_quality.json').read_text())
    rows=[];modes=[];sensitivities=[];pairs=[];models=[];inputs=[]
    for cid in IDS:
        meta=json.loads((OUT/cid/'input.json').read_text());sid=meta['parent_structure_id'];edit=meta['atom_edit']
        for name,directory,is_parent in [(sid,OLD/sid,True),(cid,OUT/cid,False)]:
            row,submodes=describe(name,directory,edit,sid,is_parent);rows.append(row);modes.extend(submodes)
            inputs.extend([directory/n for n in ['input.json','crystal_molecule.xyz','xtb_optimized.xyz','xtb.json','dft.json','normal_modes.npz','normal_modes.csv','pbe0_orbitals.npz']])
            for stage in ['xtb.json','dft.json']:
                for n in json.loads((directory/stage).read_text())['output_sha256']: inputs.append(directory/n)
            models.append(dict(calculation_id=name,candidate_id=cid,is_parent=is_parent,
                xyz=(directory/'xtb_optimized.xyz').read_text(),n_atoms=row['n_atoms'],directory=row['directory']))
        a,b=rows[-2:];mother=read(OLD/sid/'xtb_optimized.xyz');candidate=read(OUT/cid/'xtb_optimized.xyz')
        common=(mother.numbers>1)&(candidate.numbers>1)
        shell=np.zeros(len(mother),dtype=bool)
        shell[[0]+json.loads((OLD/sid/'xtb.json').read_text())['geometry']['mn_neighbor_indices']]=True
        pair=dict(candidate_id=cid,parent_structure_id=sid,common_heavy_atom_rmsd_A=rmsd(mother.positions,candidate.positions,common),
            coordination_shell_rmsd_A=rmsd(mother.positions,candidate.positions,shell),
            comparison_status='provisional_ground_state_only',optical_delta_emission_nm='',optical_delta_plqy_percentage_points='',
            optical_delta_fwhm_nm='',optical_delta_lifetime_s='')
        for key in ['MnO_mean_A','MnX_mean_A','angle_variance_sum_over5_deg2','tau4','mn_lowdin_charge_e','mn_lowdin_spin_e',
            'mn_local_d_Fock_span_eV','KS_gap_alpha_eV','KS_gap_beta_eV','alpha_HOMO_eV','alpha_LUMO_eV','beta_HOMO_eV','beta_LUMO_eV',
            'dipole_magnitude_Debye','MnX_clamped_curvature_eV_A2','MnO_clamped_curvature_eV_A2',
            'MnX_projected_centroid_cm1','MnO_projected_centroid_cm1','MnX_bandlimited_bond_rms_298K_A','MnO_bandlimited_bond_rms_298K_A',
            'changed_site_bond_length_A','changed_site_clamped_curvature_eV_A2','changed_site_stretch_centroid_cm1','n_positive_modes_0_100']:
            pair['parent_'+key]=a[key];pair['candidate_'+key]=b[key];pair['delta_'+key]=b[key]-a[key]
        pairs.append(pair)
        alt=OUT/(cid+'-CIFSTART'); ax=json.loads((alt/'xtb.json').read_text());bx=json.loads((OUT/cid/'xtb.json').read_text())
        other=read(alt/'xtb_optimized.xyz')
        sensitivities.append(dict(candidate_id=cid,main_start='substitution_on_optimized_parent',alternative_start='source_CIF_derived_design',
            main_energy_eV=bx['total_energy_eV'],alternative_energy_eV=ax['total_energy_eV'],
            alternative_minus_main_energy_meV=1000*(ax['total_energy_eV']-bx['total_energy_eV']),
            all_heavy_atom_rmsd_A=rmsd(candidate.positions,other.positions,candidate.numbers>1),
            main_min_frequency_cm1=bx['minimum_internal_frequency_cm1'],alternative_min_frequency_cm1=ax['minimum_internal_frequency_cm1'],
            alternative_negative_count=ax['all_negative_internal_count'],alternative_significant_negative_count=ax['significant_imaginary_count'],
            alternative_MnO_mean_A=ax['geometry']['mn_O_mean_A'],alternative_MnX_mean_A=ax['geometry']['mn_X_mean_A'],
            note='Same candidate formula and method permit this within-candidate energy comparison. Not a conformational free energy or global-minimum search; alternative has no DFT single point.'))
        inputs.extend([alt/n for n in ['input.json','crystal_molecule.xyz','xtb_optimized.xyz','xtb.json','normal_modes.npz','normal_modes.csv']])
    result=pd.DataFrame(rows);result.to_csv(OUT/'results.csv',index=False);result.to_csv(FEATURES,index=False)
    pd.DataFrame(modes).to_csv(OUT/'normal_modes_long.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'pair_contrasts.csv',index=False)
    pd.DataFrame(sensitivities).to_csv(OUT/'initialization_sensitivity.csv',index=False)
    dump(OUT/'optimized_models.json',models)
    measured=pd.read_csv(ROOT/'03_features/green_screen/measurements.csv',dtype=str,keep_default_na=False)
    observed=measured[measured.structure_id.isin(result.parent_structure_id)]
    observed.to_csv(OUT/'parent_measurements.csv',index=False)
    result[['calculation_id','role','predicted_emission_nm','predicted_plqy_pct','predicted_fwhm_nm','predicted_lifetime_s','optical_prediction_status']].to_csv(OUT/'optical_predictions.csv',index=False)
    findings=[]
    for p,s in zip(pairs,sensitivities):
        cid=p['candidate_id']; a=result[result.calculation_id==p['parent_structure_id']].iloc[0];b=result[result.calculation_id==cid].iloc[0]
        findings.append(dict(candidate_id=cid,
            structure=f'共同重原子配准RMSD为{p["common_heavy_atom_rmsd_A"]:.3f}Å，独立配准Mn+2O+2X壳层RMSD为{p["coordination_shell_rmsd_A"]:.4f}Å；Mn–O均长变化{p["delta_MnO_mean_A"]:+.4f}Å，Mn–X变化{p["delta_MnX_mean_A"]:+.4f}Å。这些是气相分子松弛结果，没有候选晶胞或堆积。'+('构象松弛明显；电子变化同时包含取代和几何重排，不归为纯氟电子效应。' if p['common_heavy_atom_rmsd_A']>.1 else '本对共同重原子构象变化较小，但仍未控制晶体环境。'),
            color=f'α/β KS能隙变化{p["delta_KS_gap_alpha_eV"]:+.3f}/{p["delta_KS_gap_beta_eV"]:+.3f}eV；Mn局域d-Fock跨度变化{1000*p["delta_mn_local_d_Fock_span_eV"]:+.3f}meV（亚meV小差别尚无泛函／基组／环境误差校准）。候选α/β LUMO的配体投影为{100*b.alpha_lumo_ligand_weight:.1f}%/{100*b.beta_lumo_ligand_weight:.1f}%。这些基态代理不能换算Mn发射峰，也不足以断言红移或蓝移；后续优先检验配体激发态与Mn敏化匹配。',
            efficiency=f'替换位置的C–H／C–F相对伸缩加权频率为{a.changed_site_stretch_centroid_cm1:.0f}→{b.changed_site_stretch_centroid_cm1:.0f}cm⁻¹，而局域曲率变化为{100*(b.changed_site_clamped_curvature_eV_A2/a.changed_site_clamped_curvature_eV_A2-1):+.1f}%。在氟化物同一Hessian上把F质量设为H后，加权频率为{b.same_F_potential_H_site_mass_centroid_cm1:.0f}cm⁻¹，提示质量改变对降频很重要，不把降频等同势能明显变软；所有其他C–H仍保留。Mn–X投影频率变化{p["delta_MnX_projected_centroid_cm1"]:+.1f}cm⁻¹，Mn–O变化{p["delta_MnO_projected_centroid_cm1"]:+.1f}cm⁻¹。局部高频振动通道改变，可作为检查电子–振动耦合的线索；没有耦合矩阵元、激发态与衰减速率，不能推出PLQY提高或寿命／带宽变化。',
            initialization=f'由原始设计坐标另起算的同一候选，比主路径高{s["alternative_minus_main_energy_meV"]:.2f}meV，优化后重原子RMSD为{s["all_heavy_atom_rmsd_A"]:.3f}Å。该数值仅比较同组成的两个xTB局部构型；不是晶型能差、合成稳定性或全局最低能认证。'))
    dump(OUT/'interpretation.json',dict(findings=findings,
        shared_limitations=['No periodic crystal, packing or solvent embedding.','PBE0 single points on xTB geometries; no PBE0 geometry optimization or DFT Hessian.',
        'Fixed neutral sextet, not a spin-state ranking or independent UKS orbital-stability study.','No excited-state surfaces, SOC, Huang-Rhys factors, transition strengths, energy-transfer or decay rates.',
        'Harmonic ground-state mode shifts do not establish nonradiative decay changes.','Different elemental compositions: do not subtract total energies as a fluorination reaction/stability energy.',
        'Only two designed substitutions, no statistical or causal generalization.']))
    summary=dict(main_molecules=len(result),new_candidates=2,reused_parents=2,initialization_sensitivity_runs=2,
        full_internal_modes=int(result.n_internal_modes.sum()),new_internal_modes=int(result[result.role=='designed_candidate_computed'].n_internal_modes.sum()),
        scf_converged=int(result.scf_converged.sum()),optimization_converged=int(result.optimizer_converged.sum()),
        with_negative_internal_modes=int(sum(result.n_negative_internal>0)),with_significant_negative_modes=int(sum(result.n_imaginary_below_minus20>0)),
        measured_parent_facts=len(observed),predicted_optical_values=0,
        max_local_finite_difference_relative_change=max(r['relative_local_frobenius_change'] for r in numerical['calculations']),
        note='Computed descriptors separate from parent experiments and from uncomputed optical predictions; original candidate design files remain initial snapshots.')
    dump(OUT/'summary.json',summary)
    definitions=dict(KS_gap='Separate alpha/beta Kohn-Sham HOMO-LUMO gap; not an optical transition or emission energy.',
        mn_local_d_Fock_span_eV='Generalized eigenvalue span of the nominal five Mn3d spin-averaged Fock/overlap block; not 10Dq.',
        changed_site_stretch_centroid_cm1='Positive >20cm-1 molecular modes weighted by squared relative C-H/F bond-stretch projection. Not an IR peak or intensity.',
        same_F_potential_H_site_mass_centroid_cm1='Re-diagonalize unchanged fluorinated Hessian with edited F mass set to H (1.008amu); fictitious mass-only control, not de-fluorination.',
        bandlimited_bond_rms_298K_A='Quantum harmonic bond-length RMS from >20cm-1 modes at reference298K; omits soft/negative modes; no experimental-temperature imputation.',
        curvature='v^T H v for C or Mn -u/2 and bonded atom +u/2, all other atoms fixed; not dissociation energy.',
        angle_variance='sum of six (donor-Mn-donor angle-109.47deg)^2 divided by5.',
        comparison_qualification='Same first-shell atom identities, optimizer fmax<=.005eV/A, SCF converged, abs(S2-8.75)<.5, no internal mode below-20cm-1. Allows flagged soft negative modes; not a minimum proof.')
    dump(OUT/'schema.json',dict(definitions=definitions,protocol_sha256=sha256_file(OUT/'protocol.json')))
    with zipfile.ZipFile(OUT/'optimized_structures.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for model in models:
            archive.writestr(model['calculation_id']+'_optimized.xyz',model['xyz'])
        for name in ['results.csv','pair_contrasts.csv','initialization_sensitivity.csv','parent_measurements.csv','optical_predictions.csv','protocol.json','schema.json','summary.json','README.md']:
            archive.write(OUT/name,name)
    inputs += [OUT/'protocol.json',OUT/'inputs.json',OUT/'finite_difference_quality.json',OUT/'README.md',OUT/'requirements.lock',OLD/'protocol.json',OLD/'validation.json',
        ROOT/'03_features/green_screen/measurements.csv',ROOT/'03_features/research_matrix/facts_long.csv',ROOT/'03_curated/collected/reviewed_structure_properties.csv',
        DESIGN/'manifest.json',DESIGN/'candidates.csv',Path(__file__),ROOT/'scripts/run_green_pair_physics.py',ROOT/'scripts/check_green_pair_numerics.py',
        ROOT/'scripts/run_seven_crystal_physics.py',ROOT/'scripts/analyze_seven_crystal_physics.py']
    inputs += sorted((OUT/'numerics').glob('*.npz'))
    outputs=['results.csv','normal_modes_long.csv','pair_contrasts.csv','initialization_sensitivity.csv','optimized_models.json','parent_measurements.csv','optical_predictions.csv','interpretation.json','summary.json','schema.json','optimized_structures.zip']
    dump(OUT/'manifest.json',dict(input_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in dict.fromkeys(inputs)},
        output_sha256={p:sha256_file(OUT/p) for p in outputs},feature_csv_sha256=sha256_file(FEATURES)))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__': main()
