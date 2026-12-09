#!/usr/bin/env python3
"""Build a calculation/measurement matrix and within-series physics contrasts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh, null_space
from ase import units
from ase.io import read

from build_research_matrix import ROOT,dump
from idem import sha256_file

OUT=ROOT/'04_models/seven_crystal_physics'
EDA=ROOT/'04_models/research_exploration'
FEATURES=ROOT/'03_features/seven_crystal_physics.csv'


def projected_modes(hessian,masses,positions):
    sqrt_m=np.repeat(np.sqrt(masses),3)
    center=np.average(positions,axis=0,weights=masses);r=positions-center
    rigid=[]
    for axis in np.eye(3):
        rigid.append((np.sqrt(masses)[:,None]*np.tile(axis,(len(masses),1))).ravel())
        rigid.append((np.sqrt(masses)[:,None]*np.cross(np.tile(axis,(len(masses),1)),r)).ravel())
    q=null_space(np.stack(rigid,axis=1).T)
    values,vectors=eigh(q.T@(hessian/np.outer(sqrt_m,sqrt_m))@q)
    factor=units._hbar*1e10/np.sqrt(units._e*units._amu)/units.invcm
    frequency=np.sign(values)*np.sqrt(abs(values))*factor
    modes=(q@vectors).T.reshape((-1,len(masses),3))/np.sqrt(masses)[None,:,None]
    return frequency,modes


def bond_properties(hessian,frequencies,modes,positions,mn,neighbors):
    curvatures=[];weights=[]
    for atom in neighbors:
        direction=positions[atom]-positions[mn];direction/=np.linalg.norm(direction)
        v=np.zeros_like(positions);v[atom]=direction*.5;v[mn]=-direction*.5
        curvatures.append(float(v.ravel()@hessian@v.ravel()))
        weights.append(((modes[:,atom]-modes[:,mn])@direction)**2)
    weights=np.mean(weights,axis=0)
    valid=frequencies>20.
    centroid=float(np.average(frequencies[valid],weights=weights[valid]))
    omega=2*np.pi*299792458.*100*frequencies[valid]
    # Quantum harmonic, band-limited bond-length variance at a stated reference
    # temperature. This does not fill any experimental temperature.
    reference_T=298.
    prefactor=units._hbar/(2*omega*units._amu)*1e20/np.tanh(units._hbar*omega/(2*1.380649e-23*reference_T))
    msd=float(np.sum(prefactor*weights[valid]))
    return dict(curvature_mean_eV_A2=float(np.mean(curvatures)),projected_centroid_cm1=centroid,
                bandlimited_bond_rms_A=float(np.sqrt(msd))),weights


def main():
    inputs=json.loads((OUT/'inputs.json').read_text());rows=[];mode_rows=[];raw_results=[]
    for entry in inputs:
        sid=entry['structure_id'];directory=OUT/sid
        if not all((directory/name).exists() for name in ['xtb.json','dft.json']):raise ValueError('Calculation not complete: '+sid)
        x=json.loads((directory/'xtb.json').read_text());d=json.loads((directory/'dft.json').read_text());raw_results.extend([x,d])
        ref=read(directory/'crystal_molecule.xyz');opt=read(directory/'xtb_optimized.xyz');z=opt.numbers
        with np.load(directory/'normal_modes.npz',allow_pickle=False) as data:
            hessian=data['hessian_eV_A2'];frequencies=data['frequencies_cm1'];modes=data['cartesian_modes'];masses=data['masses_amu']
        mn=int(np.where(z==25)[0][0]);distances=np.linalg.norm(ref.positions-ref.positions[mn],axis=1)
        oxygens=sorted(np.where(z==8)[0],key=lambda i:distances[i])[:2];halides=np.where(np.isin(z,[17,35,53]))[0].tolist()
        reference_donors=sorted(oxygens+halides)
        optimized_distances=np.linalg.norm(opt.positions-opt.positions[mn],axis=1)
        optimized_first_shell=sorted(sorted(np.where((z>1)&(z!=25))[0],key=lambda i:optimized_distances[i])[:4])
        same_donors=reference_donors==optimized_first_shell==sorted(x['geometry']['mn_neighbor_indices'])
        bX,wX=bond_properties(hessian,frequencies,modes,opt.positions,mn,halides)
        bO,wO=bond_properties(hessian,frequencies,modes,opt.positions,mn,oxygens)
        reference_masses=masses.copy();reference_masses[halides]=35.45
        counterfactual_f,counterfactual_modes=projected_modes(hessian,reference_masses,opt.positions)
        mass_only,_=bond_properties(hessian,counterfactual_f,counterfactual_modes,opt.positions,mn,halides)
        reference_mn_X=float(distances[halides].mean());reference_mn_O=float(distances[oxygens].mean())
        row=dict(structure_id=sid,graph_id=entry['graph_id'],series_id=entry['series_id'],halide=next(s for s in ['Cl','Br','I'] if s in entry['formula']),
            n_atoms=entry['n_atoms'],charge=0,multiplicity=6,scope='isolated_complete_molecule',source_cif=entry['cif_path'],source_doi=entry['source_doi'],
            value_kind='project_computation',method='DF-UKS PBE0/def2-SVP // spin-polarized GFN2-xTB; molecular harmonic Hessian at xTB level',
            pbe0_total_energy_Eh=d['energy_Eh'],xtb_total_energy_eV=x['total_energy_eV'],
            dft_n_ao=d['n_ao'],dft_effective_electrons=d['nelectron'],optimization_steps_final_attempt=x['optimization_steps'],
            xtb_final_attempt_elapsed_s=x['elapsed_s'],dft_elapsed_s=d['elapsed_s'],
            scf_algorithm=d.get('scf_algorithm','CDIIS'),scf_restarts=len(list(directory.glob('scf_attempt_*'))),
            optimizer_converged=x['optimizer_converged'],fmax_eV_A=x['fmax_eV_A'],minimum_internal_frequency_cm1=x['minimum_internal_frequency_cm1'],
            n_imaginary_below_minus20=x['significant_imaginary_count'],n_negative_internal=x['all_negative_internal_count'],
            n_soft_modes_0_100=x['soft_mode_count_0_100_cm1'],n_internal_modes=x['n_internal_modes'],
            saddle_reoptimization_attempts=len(list(directory.glob('saddle_attempt_*'))),
            MnX_reference_A=reference_mn_X,MnX_optimized_A=x['geometry']['mn_X_mean_A'],
            MnO_reference_A=reference_mn_O,MnO_optimized_A=x['geometry']['mn_O_mean_A'],heavy_atom_rmsd_A=x['geometry']['heavy_atom_rmsd_to_CIF_A'],
            same_first_shell_atom_indices=same_donors,scf_converged=d['scf_converged'],S2=d['S2'],
            mn_lowdin_charge_e=d['lowdin_atomic_charges_e'][mn],mn_lowdin_spin_e=d['lowdin_atomic_spins_e'][mn],
            halide_lowdin_charge_mean_e=float(np.mean([d['lowdin_atomic_charges_e'][i] for i in halides])),
            halide_lowdin_spin_sum_e=float(np.sum([d['lowdin_atomic_spins_e'][i] for i in halides])),
            mn_local_fock_d_span_spinavg_eV=d['mn_local_fock_d_span_spinavg_eV'],
            KS_gap_alpha_eV=d['frontier'][0]['KS_gap_eV'],KS_gap_beta_eV=d['frontier'][1]['KS_gap_eV'],
            dipole_Debye=float(np.linalg.norm(d['dipole_Debye'])),
            MnX_clamped_curvature_eV_A2=bX['curvature_mean_eV_A2'],MnO_clamped_curvature_eV_A2=bO['curvature_mean_eV_A2'],
            MnX_projected_frequency_cm1=bX['projected_centroid_cm1'],MnX_projected_frequency_all_X_mass_Cl_cm1=mass_only['projected_centroid_cm1'],
            MnO_projected_frequency_cm1=bO['projected_centroid_cm1'],MnX_bandlimited_bond_rms_298K_A=bX['bandlimited_bond_rms_A'],
            MnO_bandlimited_bond_rms_298K_A=bO['bandlimited_bond_rms_A'],
            qualified_for_ground_state_comparison=bool(same_donors and d['scf_converged'] and x['significant_imaginary_count']==0 and abs(d['S2']-8.75)<.5),
            note='Soft negative internal modes remain flagged; mass counterfactual changes masses only, not the Hessian. Band-limited RMS excludes <=20cm-1 modes; not a bulk Debye-Waller factor or measured T.')
        for spin,frontier in zip(['alpha','beta'],d['frontier']):
            for orbital in ['homo','lumo']:
                row[f'{spin}_{orbital}_Mn_weight']=frontier[orbital]['mn_weight']
                row[f'{spin}_{orbital}_X_weight']=frontier[orbital]['halide_weight']
        rows.append(row)
        for i,(freq,wx,wo) in enumerate(zip(frequencies,wX,wO)):
            mode_rows.append(dict(structure_id=sid,mode=i+1,frequency_cm1=float(freq),MnX_stretch_projection_per_amu=float(wx),MnO_stretch_projection_per_amu=float(wo)))
    results=pd.DataFrame(rows);results.to_csv(OUT/'results.csv',index=False);results.to_csv(FEATURES,index=False)
    parameters=json.loads((OUT/'protocol.json').read_text())
    parameters['electronic'].update(initial_scf_algorithm='Original pilot: unpolarized MINAO then CDIIS; current runner: unconstrained Mn-d5 localized initial determinant then staged CDIIS',checkpoint_restart_algorithm='Fresh localized-Mn sextet initial density, grid1 damped CDIIS preconditioning, then original grid3 final CDIIS; same final functional, basis, charge, spin and tolerance',
        damping=.2,level_shift_Eh=.2,max_memory_MB=6000,max_scf_cycles_per_attempt=150)
    parameters['actual_runs']=results[['structure_id','scf_algorithm','scf_restarts','saddle_reoptimization_attempts','fmax_eV_A','minimum_internal_frequency_cm1','S2']].to_dict('records')
    for r in parameters['actual_runs']:
        d=json.loads((OUT/r['structure_id']/'dft.json').read_text())
        r['initialization']=d.get('initialization',{'method':'Original default MINAO guess; no local-spin constraint'})
        r['numerical_phases']=d.get('scf_numerical_phases',[dict(stage='final_result',grid_level=3,solver='CDIIS',energy_tolerance_Eh=1e-8,converged=d['scf_converged'])])
    dump(OUT/'parameters.json',parameters)
    pd.DataFrame(mode_rows).to_csv(OUT/'normal_modes_long.csv',index=False)
    controls=pd.read_csv(EDA/'optical_control_shortlist.csv',dtype=str,keep_default_na=False)
    facts=pd.read_csv(ROOT/'03_features/research_matrix/facts_long.csv',dtype=str,keep_default_na=False)
    joined=facts[facts.structure_id.isin(results.structure_id)].copy()
    selected_ids=set(controls.left_fact_id)|set(controls.right_fact_id)
    joined['eligible_control_fact']=joined.fact_id.isin(selected_ids)
    joined.merge(results,on='structure_id',how='left',suffixes=('','_calculation')).to_csv(OUT/'calculation_observation_matrix.csv',index=False)
    indexed=results.set_index('structure_id');contrasts=[]
    descriptors=['mn_local_fock_d_span_spinavg_eV','KS_gap_alpha_eV','KS_gap_beta_eV','mn_lowdin_spin_e','halide_lowdin_spin_sum_e',
        'MnX_clamped_curvature_eV_A2','MnO_clamped_curvature_eV_A2','MnX_projected_frequency_cm1','MnX_projected_frequency_all_X_mass_Cl_cm1',
        'MnX_bandlimited_bond_rms_298K_A','heavy_atom_rmsd_A']
    for r in controls.to_dict('records'):
        a,b=indexed.loc[r['left_structure_id']],indexed.loc[r['right_structure_id']]
        row=dict(r,calculation_pair_qualified=bool(a.qualified_for_ground_state_comparison and b.qualified_for_ground_state_comparison),
            interpretation='Descriptive same-series contrast only; not an emission/rate prediction or an independent causal replicate.')
        left_value,right_value=float(r['left_value']),float(r['right_value'])
        if r['property']=='emission_nm':row['observed_delta_energy_eV']=1239.841984/right_value-1239.841984/left_value
        if r['property']=='lifetime':row['observed_delta_log10_lifetime']=float(np.log10(right_value/left_value))
        if r['property']=='plqy_pct':row['observed_delta_percentage_points']=100*(right_value-left_value)
        row.update({'delta_'+feature:float(b[feature]-a[feature]) for feature in descriptors})
        contrasts.append(row)
    pd.DataFrame(contrasts).to_csv(OUT/'pair_contrasts.csv',index=False)
    schema=dict(methods=parameters,definitions=dict(
        MnX_clamped_curvature_eV_A2='Mean v^T H v for a unit Mn–X relative stretch, Mn displaced -u/2 and X +u/2 with all other atoms clamped. Molecular xTB Hessian, not a relaxed bond dissociation energy.',
        MnX_projected_frequency_cm1='Mean positive (>20cm-1) internal frequency weighted by squared relative Mn–X bond-stretch projection; a descriptor, not a uniquely assigned spectral peak.',
        MnX_projected_frequency_all_X_mass_Cl_cm1='Counterfactual re-diagonalization of each unchanged molecular Hessian with all coordinated halide masses set to 35.45 amu, with translations/rotations reprojected. Separates mass from potential-curvature changes approximately.',
        bandlimited_bond_rms='Quantum-harmonic relative bond fluctuation at reference 298K, only modes >20cm-1. This reference does not fill unknown experimental T.',
        mn_local_fock_d_span_spinavg_eV='Generalized eigenvalue span of spin-averaged PBE0 Fock and overlap subblocks for the five Mn nominal3d AOs. Basis-dependent ground-state proxy, not 10Dq.',
        KS_gap='Separate alpha/beta Kohn-Sham HOMO–LUMO gaps; not a band gap or luminescence transition.',
        populations='Symmetric-Lowdin atomic populations of the PBE0 density; method/basis dependent, not formal oxidation states.'),
        exclusions='No SOC, multireference excited states, excited-state relaxation, lattice phonons, absolute PLQY/rate prediction or k_r=Phi/tau inference across unmatched excitation protocols.')
    schema['definitions']['qualified_for_ground_state_comparison']='Operational provisional screen only: same first-shell atom identities; converged SCF; no internal frequency below -20cm-1; abs(S2-8.75)<0.5. Soft negative modes are permitted but remain flagged; this does not prove a local minimum or optical validity.'
    dump(OUT/'schema.json',schema)
    finding_rows=[]
    dpepo=results[results.series_id=='S2886'].set_index('halide')
    a,b=dpepo.loc['Cl'],dpepo.loc['Br']
    finding_rows.append(dict(title='振动：质量效应与局域势能变化并不总同向。',text=(
        f'DPEPO Cl→Br的实际质量伸缩投影频率由{a.MnX_projected_frequency_cm1:.1f}降至{b.MnX_projected_frequency_cm1:.1f}cm⁻¹，'
        f'但统一X质量为Cl后由{a.MnX_projected_frequency_all_X_mass_Cl_cm1:.1f}升至{b.MnX_projected_frequency_all_X_mass_Cl_cm1:.1f}cm⁻¹。'
        '在本轮分子近似下，较低实际频率不等于势能方向更软。冻结相对伸缩曲率还包含Mn位移对其他配位键的扰动，'
        '不能直接称为孤立Mn–X键强。以下只能作机制线索，不能把基态局域振动描述符直接等同非辐射速率。')))
    finding_rows.append(dict(title='颜色：现有对照只有约0.024eV的小变化。',text=(
        f'DPEPO的507→502nm对应蓝移{1239.841984/502-1239.841984/507:.4f}eV。分子基态局域Fock跨度变化'
        f'{b.mn_local_fock_d_span_spinavg_eV-a.mn_local_fock_d_span_spinavg_eV:+.3f}eV，'
        f'α/β KS能隙变化{b.KS_gap_alpha_eV-a.KS_gap_alpha_eV:+.3f}/{b.KS_gap_beta_eV-a.KS_gap_beta_eV:+.3f}eV，'
        '本对照两种KS能隙均减小，而实测峰位蓝移，不能把KS能隙直接映射为5nm精细调色。'
        f'DPEPO两分子、两自旋LUMO的配体投影权重均不低于{min(1-r[f"{s}_lumo_Mn_weight"]-r[f"{s}_lumo_X_weight"] for _,r in dpepo.iterrows() for s in ["alpha","beta"])*100:.1f}%；'
        '这些前线能级差不代表Mn局域d–d发光。轨道投影也不是激发态或跃迁密度，不能单凭它完成激发态归属。'
        f'两个分子的气相重原子RMSD分别为{a.heavy_atom_rmsd_A:.3f}/{b.heavy_atom_rmsd_A:.3f}Å；'
        '应先检验晶体环境和构象偏移，再用Mn激发多重态处理颜色。')))
    indole=results[results.series_id=='S2016'].set_index('halide')
    triples=lambda col:'/'.join(f'{indole.loc[h,col]:.3f}' for h in ['Cl','Br','I'])
    finding_rows.append(dict(title='寿命：28.9倍差异需要跃迁与衰减机制。',text=(
        '吲哚基家族Cl/Br/I寿命为2198/576/76μs，Cl/I为28.9倍。'
        f'本轮Mn局域自旋布居依次{triples("mn_lowdin_spin_e")}e，两卤素自旋布居和为{triples("halide_lowdin_spin_sum_e")}e，'
        f'Mn–X冻结伸缩曲率为{triples("MnX_clamped_curvature_eV_A2")}eV/Å²。'
        '这些描述符可以定位电子离域和局域势能变化，却没有给出SOC矩阵元、辐射速率或非辐射速率；'
        '寿命变短不能单独证明非辐射增强。重卤素增强SOC属于待检验机制，本轮未直接计算。')))
    opnoo=results[results.series_id=='S2252'].set_index('halide');a,b=opnoo.loc['Br'],opnoo.loc['I']
    finding_rows.append(dict(title='效率：必须同时分清敏化、辐射和非辐射。',text=(
        'OPNOO的Br→I在365nm激发下QY从58%升到84%；265nm激发的寿命从173降至93μs。'
        f'实际质量的Mn–X投影频率为{a.MnX_projected_frequency_cm1:.1f}→{b.MnX_projected_frequency_cm1:.1f}cm⁻¹，'
        f'将X质量全设Cl后为{a.MnX_projected_frequency_all_X_mass_Cl_cm1:.1f}→{b.MnX_projected_frequency_all_X_mass_Cl_cm1:.1f}cm⁻¹；'
        f'相对伸缩曲率为{a.MnX_clamped_curvature_eV_A2:.2f}→{b.MnX_clamped_curvature_eV_A2:.2f}eV/Å²，'
        f'参考298K带限键长RMS为{a.MnX_bandlimited_bond_rms_298K_A:.4f}→{b.MnX_bandlimited_bond_rms_298K_A:.4f}Å。'
        '质量效应和局域势能必须分别分析。若敏化效率与辐射速率固定，简单两通道模型中只降低非辐射速率会延长寿命；'
        '这里效率提高而寿命缩短的组合提示应优先核查SOC／辐射允许性和敏化过程，不能把增益全归于振动变化。'
        '这只是待检验推论：两种光学量的激发条件不同，不能直接计算kr=QY/τ或knr；'
        '现有分子基态和谐振描述符不足以定量解释26个百分点的效率差。')))
    finding_rows.append(dict(title='这一轮的可交付结论。',text=(
        '建立了可复核的7分子基态／局域振动锚点，能比较局部键曲率、质量效应、自旋布居和气相松弛。'
        f'{int((results.n_negative_internal>0).sum())}个分子仍含负内模，'
        f'{int((results.n_imaginary_below_minus20>0).sum())}个含低于−20cm⁻¹的内模；负模未删除。'
        '现阶段不能声称已定量解释发光颜色、QY和寿命，更不应以这7点训练精度推广全库。')))
    numerical=json.loads((OUT/'finite_difference_quality.json').read_text())
    finding_rows.append(dict(title='下一步优先改物理近似。',text=(
        f'局域Hessian步长减半的最大相对变化为{max(r["local_relative_frobenius_change"] for r in numerical["calculations"])*100:.3f}%，'
        f'而分子气相优化相对CIF的重原子RMSD范围为{results.heavy_atom_rmsd_A.min():.3f}–{results.heavy_atom_rmsd_A.max():.3f}Å。'
        '步长核查不能证明模型物理准确，但提示此时更该检查晶体环境、配位几何与电子方法，'
        '而不是只提高计算输出的小数位或立即给全库批量生成所谓光学真值。')))
    dump(OUT/'interpretation.json',dict(findings=finding_rows,scope='Exploratory within-family description; no optical/rate prediction or causal attribution.'))
    summary=dict(crystals=len(results),series=results.series_id.nunique(),electronic_completed=int(results.scf_converged.sum()),
        vibration_completed=len(results),internal_modes=int(results.n_internal_modes.sum()),
        qualified_ground_state_comparisons=int(results.qualified_for_ground_state_comparison.sum()),
        crystals_with_soft_negative_modes=int((results.n_negative_internal>0).sum()),
        crystals_with_imaginary_below_minus20=int((results.n_imaginary_below_minus20>0).sum()),
        saddle_reoptimized_crystals=int((results.saddle_reoptimization_attempts>0).sum()),
        same_method_scf_restarted_crystals=int((results.scf_restarts>0).sum()),
        total_observation_context_rows=len(joined),unique_control_facts=len(selected_ids),controlled_property_contrasts=len(controls),
        largest_heavy_atom_RMSD_A=float(results.heavy_atom_rmsd_A.max()),
        note='New project calculations remain separate from reported experiments and author-computed values. No model trained or missing optical label filled.')
    dump(OUT/'summary.json',summary)
    files=[OUT/'inputs.json',OUT/'protocol.json',OUT/'preparation_manifest.json',OUT/'finite_difference_quality.json',OUT/'README.md',OUT/'requirements.lock',EDA/'optical_control_shortlist.csv',ROOT/'03_features/research_matrix/facts_long.csv',Path(__file__)]
    files+=sorted((OUT/'code').glob('*.py'))
    for r in inputs:
        directory=OUT/r['structure_id']
        files += [directory/name for name in ['input.json','xtb.json','dft.json','normal_modes.npz','xtb_optimized.xyz','crystal_molecule.xyz']]
        for archive in sorted(directory.glob('saddle_attempt_*')):
            files += list(archive.glob('restart*.json'))+list(archive.glob('*.xyz'))+[archive/'xtb.json',archive/'normal_modes.npz']
        if (directory/'scf_restart.json').exists():files += [directory/'scf_restart.json',directory/'scf_attempt_1/pbe0.log']
        for archive in directory.glob('scf_attempt_*'):
            files += list(archive.glob('*.json'))+list(archive.glob('*.log'))
    files=list(dict.fromkeys(files))
    outputs=['results.csv','normal_modes_long.csv','calculation_observation_matrix.csv','pair_contrasts.csv','schema.json','summary.json','interpretation.json','parameters.json']
    dump(OUT/'manifest.json',dict(input_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in files},
        output_sha256={p:sha256_file(OUT/p) for p in outputs},feature_csv_sha256=sha256_file(FEATURES)))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
