#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit all candidate series using current identities, periodic connectivity and conditions.

Exploratory associations, not causal effects or a new model benchmark.
"""
from collections import Counter,defaultdict
from fractions import Fraction
import hashlib
import io
import itertools
import json
from pathlib import Path
import zipfile

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr

from build_research_matrix import ROOT,OUT as MATRIX,dump
from idem import sha256_file

OUT=ROOT/'04_models/research_exploration'
DATA=ROOT/'03_features/crystal_ml'
RADIUS={'H':.31,'B':.84,'C':.76,'N':.71,'O':.66,'F':.57,'Si':1.11,'P':1.07,'S':1.05,'Cl':1.02,'As':1.19,'Se':1.20,'Br':1.20,'Te':1.38,'I':1.39}
SYMBOLS=['']+'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split()


def normid(s):return str(s).removesuffix('.0') if hasattr(str(s),'removesuffix') else str(s)[:-2] if str(s).endswith('.0') else str(s)


def connectivity(graph,meta,factor):
    z=graph['z'];sym=np.array([SYMBOLS[int(v)] for v in z]);metals=set(meta['metals'].split(';'));nonmetal=np.array([s not in metals for s in sym])
    radii=np.array([RADIUS.get(s,0) for s in sym]);i,j=graph['edge_index'];distance=graph['edge_distance']
    keep=nonmetal[i]&nonmetal[j]&(radii[i]>0)&(radii[j]>0)&(distance>0.35)&(distance<=factor*(radii[i]+radii[j]))
    edges=graph['edge_index'][:,keep];shifts=graph['edge_shift'][keep]
    net=nx.Graph();net.add_nodes_from(np.where(nonmetal)[0]);net.add_edges_from(edges.T.tolist())
    shifts_by=defaultdict(list)
    for (a,b),v in zip(edges.T,shifts):shifts_by[int(a)].append((int(b),v))
    # Periodic coordination topology includes Mn-donor bonds, not direct Mn-Mn
    # contacts. Organic skeleton identity alone cannot distinguish a dimer from
    # an infinite coordination polymer.
    all_radii=np.where(z==25,1.61,radii)
    all_keep=(all_radii[i]>0)&(all_radii[j]>0)&(distance>.35)&(distance<=factor*(all_radii[i]+all_radii[j]))&~((z[i]==25)&(z[j]==25))
    full=nx.Graph();full.add_nodes_from(range(len(z)));full.add_edges_from(graph['edge_index'][:,all_keep].T.tolist())
    full_shifts=defaultdict(list)
    for (a,b),v in zip(graph['edge_index'][:,all_keep].T,graph['edge_shift'][all_keep]):full_shifts[int(a)].append((int(b),v))
    framework=[]
    for comp in nx.connected_components(full):
        mn_count=sum(z[a]==25 for a in comp)
        if not mn_count:continue
        images={next(iter(comp)):np.zeros(3,dtype=int)};todo=list(images);cycles=[]
        while todo:
            a=todo.pop()
            for b,v in full_shifts[a]:
                want=images[a]+v
                if b not in images:images[b]=want;todo.append(b)
                elif np.any(images[b]!=want):cycles.append(images[b]-want)
        rank=int(np.linalg.matrix_rank(np.asarray(cycles))) if cycles else 0
        framework.append((rank,int(mn_count) if rank==0 else 0))
    components=[]
    for comp in nx.connected_components(net):
        if not any(sym[a]=='C' for a in comp):continue
        if len(comp)>600:return dict(error='organic_component_too_large_or_periodic')
        image={next(iter(comp)):np.zeros(3,dtype=int)};todo=list(image);periodic=False
        while todo:
            a=todo.pop()
            for b,v in shifts_by[a]:
                want=image[a]+v
                if b not in image:image[b]=want;todo.append(b)
                elif not np.array_equal(image[b],want):periodic=True
        if periodic:return dict(error='periodic_organic_network_requires_manual_topology')
        heavy=[a for a in comp if sym[a]!='H'];h=nx.Graph()
        for a in heavy:h.add_node(a,element=sym[a],attached_H=sum(sym[b]=='H' for b in net[a]))
        h.add_edges_from((a,b) for a,b in net.subgraph(heavy).edges())
        signature=nx.weisfeiler_lehman_graph_hash(h,node_attr='element',iterations=4)
        components.append((signature,h,len(comp)-len(heavy)))
    if not components:return dict(error='no_finite_carbon_component_identity_not_established')
    mn=int(sum(z==25))
    if not mn:return dict(error='no_Mn')
    grouped=defaultdict(list)
    for key,g,nH in components:grouped[key].append((g,nH))
    counts={k:str(Fraction(len(v),mn)) for k,v in grouped.items()}
    # All nonhalide full-cell stoichiometry per Mn, including H and solvate atoms.
    ratio={s:str(Fraction(int(sum(sym==s)),mn)) for s in set(sym) if s not in {'Cl','Br','I','F','Mn'}}
    return dict(error='',groups=grouped,organic_counts=counts,nonhalide_ratio=ratio,mn_atoms=mn,framework_signature=sorted(set(framework)),
        hydrogen_resolved=all(nH>0 for _,_,nH in components),component_count=len(components))


def same_organic(a,b):
    if a.get('error') or b.get('error') or a['organic_counts']!=b['organic_counts']:return False
    if not a['hydrogen_resolved'] or not b['hydrogen_resolved']:return False
    if a['nonhalide_ratio']!=b['nonhalide_ratio']:return False
    for key in a['groups']:
        left=a['groups'][key];right=b['groups'][key]
        representatives=[];counts=[]
        for group,denominator in [(left,a['mn_atoms']),(right,b['mn_atoms'])]:
            c=Counter()
            for g,_ in group:
                matches=[i for i,h in enumerate(representatives) if nx.is_isomorphic(g,h,node_match=lambda x,y:x['element']==y['element'] and x['attached_H']==y['attached_H'])]
                if matches:index=matches[0]
                else:index=len(representatives);representatives.append(g)
                c[index]+=Fraction(1,denominator)
            counts.append(c)
        if counts[0]!=counts[1]:return False
    return True


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    series=pd.read_csv(ROOT/'03_curated/collected/series.csv',dtype=str).fillna('');series.structure_id=series.structure_id.map(normid)
    registry=pd.read_csv(ROOT/'03_curated/collected/structures.csv',dtype=str).fillna('').set_index('structure_id')
    meta=pd.read_csv(DATA/'structures.csv',dtype=str).fillna('').set_index('graph_id')
    path_to_key={p:key for key,r in meta.iterrows() for p in json.loads(r.source_paths)}
    sm=pd.read_csv(MATRIX/'structure_matrix.csv',dtype={'structure_key':str}).set_index('structure_key')
    facts=pd.read_csv(MATRIX/'facts_long.csv',dtype={'structure_id':str}).fillna('')
    canonical=pd.read_csv(ROOT/'03_curated/collected/reviewed_structure_properties.csv',dtype=str).fillna('')
    reviewed_ids=set(canonical.structure_id)
    identity_reviews=json.loads((OUT/'primary_series_identity_reviews.json').read_text())
    followup=json.loads((OUT/'series_followup_identity_reviews.json').read_text())
    protocols={r['review_id']:r for r in json.loads((OUT/'series_condition_reviews.json').read_text())}
    stereo_path=OUT/'alanine_chain_stereochemistry.json'
    stereo=json.loads(stereo_path.read_text())
    if not stereo['all_pairs_pass'] or any(sha256_file(ROOT/p)!=h for p,h in stereo['input_sha256'].items()):raise ValueError('Alanine stereochemistry evidence is stale or unresolved')
    for review in identity_reviews.values():
        text=(ROOT/review['text_path']).read_text()
        page=text.split('\f')[review['pdf_page']-1] if review.get('pdf_page') else text
        if ' '.join(review['quote'].split()) not in ' '.join(page.split()):raise ValueError('Primary series identity quote missing')
    members=[];signatures={};archives={}
    for n,r in enumerate(series.to_dict('records')):
        sid=r['structure_id'];key=path_to_key.get(registry.loc[sid,'cif_path'],'') if sid in registry.index else ''
        errors=[];tier=meta.loc[key,'quality_tier'] if key else ''
        exact=bool(sid and (r['structure_link_rule']=='single_cif' or sid in reviewed_ids))
        if not key:errors.append('no_exact_CIF')
        if not exact:errors.append('ambiguous_or_formula_based_structure_link')
        if tier not in {'A','B'}:errors.append('not_ordered_AB')
        if key and 'Mn' not in meta.loc[key,'elements'].split(';'):errors.append('no_Mn')
        if key and set(meta.loc[key,'metals'].split(';'))!={'Mn'}:errors.append('other_metals_outside_Mn_only_analysis_scope')
        if key and tier in {'A','B'} and key not in signatures and 'Mn' in meta.loc[key,'elements'].split(';'):
            row=meta.loc[key];arc=row.graph_archive
            if arc not in archives:archives[arc]=zipfile.ZipFile(DATA/arc)
            blob=archives[arc].read(row.graph_member)
            if hashlib.sha256(blob).hexdigest()!=row.npz_sha256:raise ValueError('Source graph checksum mismatch')
            with np.load(io.BytesIO(blob),allow_pickle=False) as a:g={k:a[k] for k in a.files}
            signatures[key]={factor:connectivity(g,row.to_dict(),factor) for factor in [1.15,1.25]}
        if key in signatures and any(s['error'] for s in signatures[key].values()):errors+=sorted({s['error'] for s in signatures[key].values() if s['error']})
        members.append(dict(member_id=f'MEMBER{n+1:04d}',**r,graph_id=key,quality_tier=tier,
            current_identity_reviewed=sid in reviewed_ids,exact_link=exact,eligibility='structure_candidate' if not errors else 'requires_resolution',
            reasons=';'.join(errors),source_doi=registry.loc[sid,'doi'] if sid in registry.index else '',
            cif_path=registry.loc[sid,'cif_path'] if sid in registry.index else ''))
    for a in archives.values():a.close()
    members=pd.DataFrame(members);members.to_csv(OUT/'series_members.csv',index=False)
    pairs=[]
    for series_id,rr in members.groupby('series_id',sort=True):
        for left,right in itertools.combinations(rr.to_dict('records'),2):
            reasons=[];ka,kb=left['graph_id'],right['graph_id'];sa,sb=left['structure_id'],right['structure_id']
            if left['nominal_composition']==right['nominal_composition']:reasons.append('same_nominal_halide_not_a_replacement')
            if left['eligibility']!='structure_candidate' or right['eligibility']!='structure_candidate':reasons.append('member_identity_quality_or_composition_unresolved')
            stable=False;same_cn=False;same_sg=False;same_t=False;framework_same=False
            if not reasons:
                stable=all(same_organic(signatures[ka][f],signatures[kb][f]) for f in [1.15,1.25])
                if not stable:reasons.append('organic_identity_protonation_or_nonhalide_stoichiometry_differs')
                framework_same=all(signatures[ka][f].get('framework_signature')==signatures[kb][f].get('framework_signature') for f in [1.15,1.25])
                if not framework_same:reasons.append('periodic_coordination_topology_or_nuclearity_differs')
                same_cn=str(sm.loc[ka,'mn_contact_set'])==str(sm.loc[kb,'mn_contact_set'])
                if not same_cn:reasons.append('Mn_contact_environment_differs')
                same_sg=sm.loc[ka,'space_group_number']==sm.loc[kb,'space_group_number']
                if not same_sg:reasons.append('space_group_differs')
                ta,tb=sm.loc[ka,'diffraction_temperature_K'],sm.loc[kb,'diffraction_temperature_K']
                same_t=np.isfinite(ta) and np.isfinite(tb) and abs(ta-tb)<=5
                if not same_t:reasons.append('diffraction_temperatures_missing_or_over_5K_apart')
            review=identity_reviews.get(series_id,{})
            if review.get('decision')=='exclude_topology_change':reasons.append('primary_paper_confirms_dimer_vs_polymer_change')
            supported=not reasons
            primary_verified=supported and review.get('decision')=='verified_same_ligand_family' and {sa,sb}<=set(review['structure_ids'])
            primary_hold=supported and review.get('decision')=='reviewed_hold'
            pairs.append(dict(pair_id=f'PAIR{len(pairs)+1:04d}',series_id=series_id,left_member_id=left['member_id'],right_member_id=right['member_id'],
                left_structure_id=sa,right_structure_id=sb,left_halide=left['nominal_composition'],right_halide=right['nominal_composition'],
                left_graph_id=ka,right_graph_id=kb,connectivity_supported=stable,periodic_framework_same=framework_same,same_Mn_contact_set=same_cn,same_space_group=same_sg,
                diffraction_temperatures_within_5K=bool(same_t),structure_supported=supported,primary_identity_verified=primary_verified,
                status='primary_verified_comparable_structure_pair' if primary_verified else 'primary_reviewed_comparison_on_hold' if primary_hold else 'connectivity_supported_needs_primary_identity_review' if supported else 'not_currently_comparable',
                source_evidence_scope=review.get('evidence_scope','Locally reviewed primary main text'),review_blocker=review.get('unresolved',''),
                substitution_site=review.get('substitution_site','coordinated_halide' if primary_verified else ''),
                reasons=';'.join(reasons),note='Distance-inferred connectivity checked at 1.15/1.25 covalent radii, graph isomorphism and H attachments; not a canonical SMILES/formal-charge certificate.'))
    pair=pd.DataFrame(pairs);pair.to_csv(OUT/'series_pairs_audit.csv',index=False)
    summaries=[]
    for sid,d in members.groupby('series_id',sort=True):
        pp=pair[pair.series_id==sid]
        summaries.append(dict(series_id=sid,members=len(d),members_with_CIF=int((d.graph_id!='').sum()),structure_candidates=int((d.eligibility=='structure_candidate').sum()),
            structure_supported_pairs=int(pp.structure_supported.sum()),primary_verified_pairs=int(pp.primary_identity_verified.sum()),
            status='primary_verified_pair_available' if pp.primary_identity_verified.any() else 'primary_reviewed_comparison_on_hold' if (pp.status=='primary_reviewed_comparison_on_hold').any() else 'structure_supported_needs_primary_review' if pp.structure_supported.any() else 'insufficient_comparability',
            blockers_json=json.dumps(Counter(x for reason in d.reasons for x in reason.split(';') if x))))
    pd.DataFrame(summaries).to_csv(OUT/'series_audit_229.csv',index=False)
    # Property comparisons require exact identities before conditions are considered.
    comparisons=[]
    for p in pairs:
        if not p['primary_identity_verified']:continue
        a=facts[(facts.structure_id==p['left_structure_id'])&(facts.value_kind=='reported_measurement')&(facts.emission_channel=='mn')]
        b=facts[(facts.structure_id==p['right_structure_id'])&(facts.value_kind=='reported_measurement')&(facts.emission_channel=='mn')]
        for prop in sorted(set(a.property)&set(b.property)):
            for x,y in itertools.product(a[a.property==prop].to_dict('records'),b[b.property==prop].to_dict('records')):
                temp=bool(str(x['temperature_K']) and str(y['temperature_K']) and float(x['temperature_K'])==float(y['temperature_K']))
                excitation=bool(str(x['excitation_nm']) and str(y['excitation_nm']) and float(x['excitation_nm'])==float(y['excitation_nm']))
                state=x['sample_state']!='' and x['sample_state']==y['sample_state'];same_doi=x['source_doi']==y['source_doi']
                pid=x.get('protocol_id','');common_protocol=bool(pid and pid==y.get('protocol_id','') and x.get('method') and x['method']==y.get('method'))
                room=bool(common_protocol and protocols[pid]['comparable_temperature']=='explicit_common_room_text' and x['temperature_text']==y['temperature_text']=='room_temperature')
                band=prop!='lifetime' or bool(x['monitoring_nm'] and y['monitoring_nm'] and (x['monitoring_nm']==y['monitoring_nm'] or pid=='PR_S2252_LIFETIME'))
                strict=bool(temp and excitation and state and same_doi and band)
                room_control=bool(room and excitation and state and same_doi and band)
                tier='A_numeric_temperature' if strict else 'B_common_reported_room_temperature' if room_control else 'C_conditions_incomplete_or_different'
                comparisons.append(dict(series_id=p['series_id'],pair_id=p['pair_id'],property=prop,left_fact_id=x['fact_id'],right_fact_id=y['fact_id'],
                    left_structure_id=x['structure_id'],right_structure_id=y['structure_id'],left_value=float(x['value']),right_value=float(y['value']),unit=x['unit'],
                    delta_right_minus_left=float(y['value'])-float(x['value']),explicit_same_temperature=temp,explicit_same_excitation=excitation,same_sample_state=state,
                    strict_conditions=strict,explicit_common_room_protocol=room,target_band_comparable=band,comparison_tier=tier,eligible_for_optical_control=bool(strict or room_control),
                    comparability='explicit_matched_numeric_conditions' if strict else 'common_explicit_room_temperature_protocol' if room_control else 'conditional_excitation_or_method_missing',
                    conditions_note='A requires numeric T; B separately permits an explicit shared room-temperature protocol, never converting r.t. to a number. Property-specific excitation and sample must match; lifetime monitor follows the same native Mn band, with 520/515 nm difference retained for OPNOO.'))
    pd.DataFrame(comparisons).to_csv(OUT/'verified_series_property_comparisons.csv',index=False)
    controls=pd.DataFrame(comparisons)
    controls[controls.eligible_for_optical_control].to_csv(OUT/'optical_control_shortlist.csv',index=False)
    material_controls=[]
    selected_controls=controls[controls.eligible_for_optical_control]
    for sid in sorted(set(selected_controls.left_structure_id)|set(selected_controls.right_structure_id)):
        rows=selected_controls[(selected_controls.left_structure_id==sid)|(selected_controls.right_structure_id==sid)]
        ids=sorted({r.left_fact_id if r.left_structure_id==sid else r.right_fact_id for r in rows.itertuples()})
        material_controls.append(dict(structure_id=sid,cif_path=registry.loc[sid,'cif_path'],source_doi=registry.loc[sid,'doi'],
            series_ids=';'.join(sorted(set(rows.series_id))),comparison_tiers=';'.join(sorted(set(rows.comparison_tier))),
            properties=';'.join(sorted(set(rows.property))),fact_ids=';'.join(ids),
            note='Eligibility is per property/protocol, not a declaration that all properties of this material are comparable.'))
    pd.DataFrame(material_controls).to_csv(OUT/'optical_control_materials.csv',index=False)
    pair[pair.primary_identity_verified].to_csv(OUT/'structure_electronic_control_pairs.csv',index=False)
    pd.DataFrame([dict(series_id=sid,structure_ids=';'.join(r['ids']),identity=r['name'],decision=r['status'],
        source_scope=r['scope'],substitution_site=r['substitution'],conclusion=r['note'],missing_evidence=r.get('missing',''),
        sources_json=json.dumps(r['sources'],ensure_ascii=False)) for sid,r in followup.items()]).to_csv(OUT/'followup_8_series.csv',index=False)
    # Canonical optical data plus the explicitly added primary facts; one predeclared
    # room-temperature / unknown-temperature representative per structure/property.
    selected=[]
    for prop in ['emission_nm','plqy_pct','lifetime','fwhm_nm']:
        pool=facts[(facts.property==prop)&(facts.value_kind=='reported_measurement')&(facts.emission_channel=='mn')&(facts.structure_id!='')]
        for sid,d in pool.groupby('structure_id'):
            key=path_to_key.get(registry.loc[sid,'cif_path'],'')
            if not key or meta.loc[key,'quality_tier'] not in {'A','B'}:continue
            candidates=[]
            for f in d.to_dict('records'):
                if f['condition_scope']=='unlocalized_temperature_series':continue
                if prop=='lifetime' and f['lifetime_regime']!='reported_us_ms':continue
                if str(f['temperature_K']):
                    if not 283<=float(f['temperature_K'])<=313:continue
                    priority=0
                else:priority=1 if 'room' in f['temperature_text'].lower() else 2
                candidates.append((priority,str(f['fact_id']),f))
            if not candidates:continue
            priority,_,f=min(candidates,key=lambda a:(a[0],a[1]));r=sm.loc[key]
            selected.append(dict(fact_id=f['fact_id'],structure_id=sid,graph_id=key,property=prop,value=float(f['value']),source_doi=f['source_doi'],
                temperature_status='explicit_283_313K' if priority==0 else 'room_text' if priority==1 else 'unknown',
                halide_class=';'.join(e for e in ['F','Cl','Br','I'] if e in json.loads(r['mn_ligand_elements_json'])),
                pure_tetrahedron=str(r.mn_contact_set)=='4' and float(r.mn_halide_fraction)==1,
                **{c:r[c] for c in ['mn_contact_mean','mn_distance_mean_A','mn_distance_sd_A','mn_angle_variance_mean','mn_tau4_mean','density_g_cm3','volume_per_occupied_atom_A3','halide_atomic_fraction']}))
    sel=pd.DataFrame(selected);sel.to_csv(OUT/'exploratory_selection.csv',index=False)
    features=['mn_contact_mean','mn_distance_mean_A','mn_distance_sd_A','mn_angle_variance_mean','mn_tau4_mean','density_g_cm3','volume_per_occupied_atom_A3','halide_atomic_fraction']
    associations=[];rng=np.random.default_rng(20261102)
    for prop,d in sel.groupby('property'):
        for scope,group in [('all_AB',d),('pure_MnX4',d[d.pure_tetrahedron]),('pure_MnBr4',d[d.pure_tetrahedron&(d.halide_class=='Br')])]:
            for feature in features:
                g=group[np.isfinite(pd.to_numeric(group[feature]))].copy()
                if len(g)<6 or g[feature].nunique()<3 or g.value.nunique()<3:continue
                y=np.log10(g.value) if prop=='lifetime' else 100*g.value if prop=='plqy_pct' else g.value
                rho=float(spearmanr(g[feature],y).statistic)
                # Formal sensitivity uses ONE target-blind, ID-sorted representative
                # per paper, so a prolific paper is not many independent tests.
                independent=g.sort_values('structure_id').drop_duplicates('source_doi')
                p=None;rho_paper=None
                if len(independent)>=6 and independent[feature].nunique()>=3 and independent.value.nunique()>=3:
                    x=rankdata(independent[feature]);yy=rankdata(independent.value);x-=x.mean();yy-=yy.mean();den=np.linalg.norm(x)*np.linalg.norm(yy)
                    rho_paper=float(x@yy/den);permuted=np.stack([rng.permutation(yy) for _ in range(4999)]);rr=permuted@x/den
                    p=float((1+sum(abs(rr)>=abs(rho_paper)-1e-12))/5000)
                associations.append(dict(property=prop,scope=scope,feature=feature,n_structures=len(g),n_papers=g.source_doi.nunique(),rho_material=rho,
                    rho_one_representative_per_paper=rho_paper,p_paper_permutation=p,q_bh=None,
                    missing_temperature=int((g.temperature_status=='unknown').sum()),interpretation='Exploratory association; paper representative choice and missing conditions limit inference; not causal.'))
    valid=[r for r in associations if r['p_paper_permutation'] is not None]
    order=sorted(range(len(valid)),key=lambda i:valid[i]['p_paper_permutation']);last=1.
    for rank in range(len(order)-1,-1,-1):
        i=order[rank];last=min(last,valid[i]['p_paper_permutation']*len(order)/(rank+1));valid[i]['q_bh']=last
    pd.DataFrame(associations).to_csv(OUT/'associations.csv',index=False)
    # Supplied-paper contrasts are explicitly conditional, not additional verified
    # 229-series experiments and not independent rows for every Mn site.
    seed=json.loads((ROOT/'03_curated/collected/verified_literature/dataset.json').read_text())
    rr=seed['records'];values={(r['material_id'],r['property']):r['value_normalized'] for r in rr if not r.get('site_label')}
    contrasts=[]
    for a,b,change in [('CEJ2026_Y1','CEJ2026_Y2','organic_halogen_Cl_to_Br_fixed_inorganic_Cl'),('CEJ2026_Y3','CEJ2026_Y4','organic_halogen_Cl_to_Br_fixed_inorganic_Br'),
        ('CEJ2026_Y1','CEJ2026_Y3','inorganic_Cl_to_Br_fixed_organic_Cl'),('CEJ2026_Y2','CEJ2026_Y4','inorganic_Cl_to_Br_fixed_organic_Br'),('CC2024_form1','CC2024_form2','polymorph_change')]:
        contrasts.append(dict(left_material=a,right_material=b,change=change,
            emission_delta_nm=values[(b,'emission_peak_nm')]-values[(a,'emission_peak_nm')],plqy_delta_percentage_points=100*(values[(b,'plqy_fraction')]-values[(a,'plqy_fraction')]),
            fwhm_delta_nm=values[(b,'fwhm_nm')]-values[(a,'fwhm_nm')],lifetime_ratio=values[(b,'lifetime_s')]/values[(a,'lifetime_s')],
            strict_conditions=False,limitations='Missing property-specific matched optical conditions; changing crystal packing/phase and, for Y3, diffraction temperature. CC2024 form1 CIF absent. No isolated causal effect.'))
    pd.DataFrame(contrasts).to_csv(OUT/'supplied_paper_conditional_contrasts.csv',index=False)
    summary=dict(series=series.series_id.nunique(),members=len(members),enumerated_pairs=len(pair),unique_CIF_references=members[members.structure_id!=''].structure_id.nunique(),
        member_eligibility=members.eligibility.value_counts().to_dict(),series_status=Counter(r['status'] for r in summaries),pair_status=pair.status.value_counts().to_dict(),
        property_comparisons=len(comparisons),strict_optical_comparisons=sum(r['strict_conditions'] for r in comparisons),
        optical_control_comparisons=int(controls.eligible_for_optical_control.sum()),optical_control_series=int(controls[controls.eligible_for_optical_control].series_id.nunique()),
        optical_control_materials=len(material_controls),
        comparison_tiers=controls.comparison_tier.value_counts().to_dict(),followup_8_status=Counter(r['status'] for r in followup.values()),
        representative_counts=sel.property.value_counts().to_dict(),association_tests=len(associations),paper_permutation_tests=len(valid),
        fdr_below_005=[r for r in valid if r['q_bh']<.05],conditional_supplied_contrasts=len(contrasts),
        note='All 229 series audited. Connectivity support is not published chemical identity; only individually reviewed primary-identity pair can become a verified optical comparison.')
    dump(OUT/'summary.json',summary)
    dump(OUT/'policy.json',dict(organic_identity='Element-labelled connectivity plus attached H graph isomorphism stable at covalent-radius factors 1.15 and 1.25; organic-component ratios and all nonhalide stoichiometry per Mn equal.',
        structure_comparison='Both ordered A/B, exact/reviewed CIF links, only Mn as metal, same periodic coordination winding rank and finite-cluster Mn nuclearity at both radius thresholds, same contact-set/space group, reported diffraction T within 5 K (screening tolerance, not exact isothermality).',
        optical_comparison='A: explicit identical numeric optical T, excitation/sample and native band. B: separately identified common primary-reported room-temperature protocol, same property-specific excitation/sample/native band; numeric T remains missing. Unknown conditions are never matched by default.',
        statistics='Target-blind room-temperature-priority one observation per structure; 4999 permutations on one ID-sorted representative per paper, global BH correction across all tested property/scope/feature sensitivities.',
        limits='No causal attribution; no rate constants, no missing-property filling, no global regression of incompatible S/Delta definitions.'))
    inputs=[ROOT/'03_curated/collected/series.csv',ROOT/'03_curated/collected/structures.csv',ROOT/'03_curated/collected/reviewed_structure_properties.csv',MATRIX/'manifest.json',MATRIX/'facts_long.csv',MATRIX/'structure_matrix.csv',DATA/'manifest.json',OUT/'primary_series_identity_reviews.json',Path(__file__)]+[ROOT/r['text_path'] for r in identity_reviews.values()]
    inputs += [stereo_path,OUT/'series_followup_identity_reviews.json',OUT/'series_condition_reviews.json']+[ROOT/e['text_path'] for r in followup.values() for e in r['sources']]
    source_manifest=ROOT/'00_raw/literature/series_review_20261102/source_manifest.json'
    inputs += [source_manifest]+[ROOT/p for p in json.loads(source_manifest.read_text())['hashes']]
    dump(OUT/'manifest.json',dict(input_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in inputs},
        output_sha256={p.name:sha256_file(p) for p in OUT.iterdir() if p.is_file() and p.name not in {'manifest.json','validation.json','browser_validation.json'}}))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
