#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build source-preserving structure / electronic-vibrational / optical matrices.

Does not change canonical optical labels, add imputed measurements, or train models.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from idem import atomic_write_text,sha256_file

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'03_features/research_matrix'
SEED=ROOT/'03_curated/collected/verified_literature/dataset.json'
TARGETS=ROOT/'03_curated/collected/reviewed_structure_properties.csv'
WORD=ROOT/'08_new_data/1028_MLv.s.文献验证/使用说明.docx'
SCREEN=ROOT/'05_deliverables/cif_screen'
CORE={'emission_peak_nm':'emission_nm','fwhm_nm':'fwhm_nm','plqy_fraction':'plqy_pct','lifetime_s':'lifetime'}
OPTICAL=set(CORE.values())|{'fwhm_wavenumber_cm-1'}
DEFINITIONS={
    'bond_angle_variance_deg2':'Author-reported angle variance; CC2024 SI image uses sum((angle-109.47)^2)/5; other definitions not presumed equivalent.',
    'bond_length_distortion':'Author-reported Delta_d; source-specific formula not fully verified without complete SI. Do not equate to recomputed quadratic variance.',
    'huang_rhys_S':'Linewidth-vs-temperature fitted S; fit models/units/ranges differ or lack SI. Not pooled as interchangeable values.',
    'crystal_field_10Dq_cm-1':'Author excitation-spectrum-derived 10Dq; not Dq and not a DFT/xTB one-electron gap.',
    'crystal_field_Dq_over_B':'Dq/B exactly as written; do not treat as 10Dq/B.',
    'racah_B_cm-1':'Author excitation-spectrum-derived B; not a value inverted from the target emission.',
    'racah_C_cm-1':'Author excitation-spectrum-derived C; distinct from crystal-field splitting.',
    'thermal_fit_energy_meV':'Author calls CEJ value exciton binding energy; thermal fit interpretation retained, not equated with quenching barrier.',
    'thermal_quenching_activation_meV':'Arrhenius quenching barrier; not an interchangeable exciton binding energy.',
    'optical_gap_eV':'Author absorption-derived optical gap; distinct from calculated electronic gap and emission energy.',
    'dft_gap_eV':'Author calculated band gap; computational label, not experimental emission.',
    'phonon_fit_energy_meV':'Author fitted effective phonon energy; not independently measured full phonon spectrum.',
    'nearest_Mn_Mn_A':'Author-reported nearest Mn distance; verify phase/temperature before comparing with CIF values.'}


def dump(path,value):atomic_write_text(str(path),json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def geometry_key(r):return r.get('geometry_key') or r['sha256']+':'+r.get('block','')


def geometry_summary(raw):
    sites=[s for s in raw.get('metal_sites',[]) if s['element']=='Mn'];out={'mn_asu_sites':len(sites)}
    def average(name,values,weights):out[name]=float(np.average(values,weights=weights)) if values and sum(weights)>0 else None
    w=[s['occupancy'] for s in sites]
    average('mn_contact_mean',[s['coordination_proxy'] for s in sites],w)
    out['mn_contact_max']=max((s['coordination_proxy'] for s in sites),default=None)
    denom=sum(s['coordination_proxy']*s['occupancy'] for s in sites)
    out['mn_halide_fraction']=sum(s['halide_neighbors']*s['occupancy'] for s in sites)/denom if denom else None
    ds=[d for s in sites for d in s['bond_lengths_A']];dw=[s['occupancy'] for s in sites for d in s['bond_lengths_A']]
    average('mn_distance_mean_A',ds,dw)
    out['mn_distance_sd_A']=float(np.sqrt(np.average((np.asarray(ds)-out['mn_distance_mean_A'])**2,weights=dw))) if ds else None
    for source,dest in [('tau4','mn_tau4_mean'),('angle_variance_sum_over_5_deg2','mn_angle_variance_mean')]:
        valid=[s for s in sites if s.get(source) is not None];average(dest,[s[source] for s in valid],[s['occupancy'] for s in valid])
    out['mn_contact_set']=';'.join(map(str,sorted({s['coordination_proxy'] for s in sites})))
    out['mn_ligand_elements_json']=json.dumps(dict(Counter(e for s in sites for e in s['ligand_elements'])),sort_keys=True)
    return out


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    seed=json.loads(SEED.read_text());sources={s['source_id']:s for s in seed['sources']};materials={m['material_id']:m for m in seed['materials']}
    structures={s['structure_id']:s for s in seed['structures']}
    for source in sources.values():
        if source.get('pdf_path') and sha256_file(ROOT/source['pdf_path'])!=source['pdf_sha256']:raise ValueError('Primary PDF changed')
    canonical=pd.read_csv(TARGETS,dtype=str,keep_default_na=False).to_dict('records')
    models=[json.loads(line) for line in (SCREEN/'modeling_features.jsonl').read_text().splitlines()]
    raw=json.loads((SCREEN/'all_cifs.json').read_text());raw_by_key={geometry_key(r):r for r in raw}
    registry=pd.read_csv(ROOT/'03_curated/collected/structures.csv',dtype=str,keep_default_na=False).set_index('structure_id')
    path_to_key={p:r['structure_key'] for r in models for p in r['source_paths']}
    graph_meta=pd.read_csv(ROOT/'03_features/crystal_ml/structures.csv',dtype=str,keep_default_na=False).set_index('graph_id')
    family=pd.read_csv(ROOT/'03_features/reviewed_material_families.csv',dtype=str).set_index('structure_id')
    material_map={m['material_id']:(structures[m['structure_id']].get('cod_id') or m['structure_id']) if m.get('structure_id') else '' for m in materials.values()}
    def entity(sid,material=''):return 'STRUCT:'+sid if sid else 'MATERIAL:'+material
    facts=[]
    for r in canonical:
        sid=r['structure_id'];facts.append(dict(fact_id=r['measurement_id'],entity_id=entity(sid),structure_id=sid,material_id='',
            property=r['property'],value=float(r['value_si']),unit=r['unit_si'],raw_value=r['value_raw'],raw_unit=r['unit_raw'],
            value_kind='reported_measurement',emission_channel=r['emission_channel'],channel_status=r['channel_assignment_status'],
            lifetime_regime=r['lifetime_regime'],condition_scope=r['condition_scope'],temperature_K=r['temperature_value'],temperature_text=r['temperature_text'],
            excitation_nm=r['excitation_nm'],monitoring_nm=r['monitoring_nm'],sample_state=r['sample_state'],phase=r['sp_phase'],site_label='',
            source_doi=r['sp_source_doi'],source_file=r['source_file'],source_text_path=r['sp_source_text_path'],pdf_page=r['page'],
            locator=r['page_table_figure'],evidence=r['sp_evidence_quote'] or r['sp_evidence_context'],evidence_level=r['sp_quote_verified'],
            evidence_json=r['source_evidence_json'],definition='Experimental '+r['property']+' at stated conditions; missing remains missing.',
            potential_target_leakage='not_as_input_to_its_own_target',notes=r['sp_review_note']))
    included={f['fact_id'] for f in facts};quote_checks=[]
    for r in seed['records']:
        source=sources[r['source_id']];sid=material_map[r['material_id']];prop=CORE.get(r['property'],r['property'])
        if r.get('evidence_quote'):
            text=(ROOT/source['text_path']).read_text().split('\f')[r['pdf_page']-1]
            okay=' '.join(r['evidence_quote'].split()) in ' '.join(text.split());quote_checks.append(okay)
            if not okay:raise ValueError('Primary quote no longer located: '+r['record_id'])
        if r['record_id'] in included:continue
        facts.append(dict(fact_id=r['record_id'],entity_id=entity(sid,r['material_id']),structure_id=sid,material_id=r['material_id'],
            property=prop,value=r['value_normalized'],unit=r['unit_normalized'],raw_value=r['value_raw'],raw_unit=r['unit_raw'],value_kind=r['value_kind'],
            emission_channel='mn' if r['property'] in CORE else '',channel_status='author_reported; TDMP multi-band contexts retained' if r['material_id']=='MTP2022_TDMP' else 'author_reported',
            lifetime_regime='reported_us_ms' if prop=='lifetime' else 'not_applicable',condition_scope='source_specific_partial_conditions',
            temperature_K=r.get('temperature_K') if r.get('temperature_K') is not None else '',temperature_text=r.get('temperature_text') or '',
            excitation_nm=r.get('excitation_nm') if r.get('excitation_nm') is not None else '',monitoring_nm=r.get('monitoring_nm') if r.get('monitoring_nm') is not None else '',
            sample_state=r.get('sample_state') or '',phase=materials[r['material_id']]['phase'],site_label=r.get('site_label') or '',
            source_doi=source.get('doi') or sources[materials[r['material_id']]['source_id']]['doi'],source_file=source.get('pdf_path') or str(WORD.relative_to(ROOT)),source_text_path=source.get('text_path') or '',pdf_page=r.get('pdf_page') or '',locator=r['locator'],
            evidence=r.get('evidence_quote') or '',evidence_level='primary_pdf_text_reviewed' if r.get('evidence_quote') else 'supplied_SI_image_only',
            evidence_json='',definition=DEFINITIONS.get(r['property'],'Source-specific optical measurement; conditions not transferred across properties.'),
            potential_target_leakage='spectral_fit_not_available_from_candidate_CIF' if r['property'] in {'huang_rhys_S','racah_B_cm-1','racah_C_cm-1','crystal_field_10Dq_cm-1','crystal_field_Dq_over_B','thermal_fit_energy_meV','thermal_quenching_activation_meV','phonon_fit_energy_meV'} else 'separate_task',notes=r.get('notes') or ''))
    # Values in supplied Word's SI screenshot, not present in the frozen seed's
    # structural facts. Reported site labels are NOT assumed to map to CIF labels.
    for i,(material,site,value) in enumerate([('CC2024_form1','',7.2e-6),('CC2024_form2','Mn1',10.4e-6),('CC2024_form2','Mn2',1.4e-5),('CC2024_form2','Mn3',3.1e-7)],1):
        source=sources['CC2024'];sid=material_map[material]
        facts.append(dict(fact_id=f'WORD_S4_DELTA_{i}',entity_id=entity(sid,material),structure_id=sid,material_id=material,property='bond_length_distortion',value=value,
            unit='dimensionless',raw_value=str(value),raw_unit='dimensionless',value_kind='reported_derived',emission_channel='',channel_status='',lifetime_regime='not_applicable',
            condition_scope='reported_structure_site_not_optical_condition',temperature_K='',temperature_text='',excitation_nm='',monitoring_nm='',sample_state='',phase=materials[material]['phase'],site_label=site,
            source_doi=source['doi'],source_file=str(WORD.relative_to(ROOT)),source_text_path='',pdf_page='',locator='Embedded image6.png, Table S4, '+(site or 'compound 1'),
            evidence='Supplied original-SI screenshot: '+str(value),evidence_level='supplied_SI_image_only',evidence_json='',definition=DEFINITIONS['bond_length_distortion'],potential_target_leakage='structure_derived_label; formula_convention_unverified',
            notes='Full SI not supplied. Reported site label has no independently established atom-label correspondence to CIF. Not averaged into a material label.'))
    # Re-read primary Table 2 and Fig.3 (PDF page 5, printed page 4). This is
    # property-specific recovery, not defaulting all room-temperature data to 298 K.
    dpepo_text=ROOT/'02_extracted/pdf_text/c4dt03694h.txt';page=dpepo_text.read_text().split('\f')[4]
    page_norm=' '.join(page.split())
    for needle in ['solid state under 298K','measured at 298K','303 nm','507','502','70','64']:
        if needle not in page_norm:raise ValueError('DPEPO primary page cue missing: '+needle)
    template=next(f for f in facts if f['structure_id']=='7033488').copy()
    for i,(sid,prop,value,unit,rawval,rawunit) in enumerate([
        ('7033488','emission_nm',507.,'nm','507','nm'),('7033488','plqy_pct',.32,'fraction','32','%'),
        ('7033489','lifetime',.0005,'s','0.5','ms'),('7033490','lifetime',.0001,'s','0.1','ms'),('7033490','plqy_pct',.64,'fraction','64','%')],1):
        f=template.copy();f.update(fact_id=f'PRIMARY_DPEPO_{i}',entity_id=entity(sid),structure_id=sid,property=prop,value=value,unit=unit,raw_value=rawval,raw_unit=rawunit,
            lifetime_regime='reported_us_ms' if prop=='lifetime' else 'not_applicable',phase=registry.loc[sid,'space_group'],source_file='00_raw/literature/c4dt03694h.pdf',pdf_page='5',
            locator='Table 2 and Fig.3, compound '+{'7033488':'1','7033489':'2','7033490':'3'}[sid],evidence=page_norm,
            evidence_level='primary_table_visual_and_text_review',evidence_json='',definition='Primary Table 2 material value; property-specific conditions only.',notes='New primary-source fact in research matrix, not silently inserted into the frozen 103-row modeling pool.')
        facts.append(f)
    recoveries=[]
    for f in facts:
        if f['source_doi']=='10.1039/c4dt03694h' and f['structure_id'] in {'7033488','7033489','7033490'} and f['property'] in CORE.values():
            previous={k:f[k] for k in ['temperature_K','temperature_text','excitation_nm','sample_state']}
            f.update(temperature_K='298',temperature_text='',sample_state='solid',condition_scope='Table2_298K_solid; excitation_only_from_property_specific_Fig3')
            if f['property']=='emission_nm':f['excitation_nm']='303'
            # No transfer of Fig.3 excitation to PLQY or lifetime measurements.
            recoveries.append(dict(fact_id=f['fact_id'],before_json=json.dumps(previous),after_json=json.dumps({k:f[k] for k in previous}),
                source_file='00_raw/literature/c4dt03694h.pdf',pdf_page=5,evidence='Table 2: solid state under 298K. Fig.3: emission measured at 298K (lambda_ex = 303 nm).'))
    for i,(prop,value) in enumerate([('ligand_singlet_energy_cm-1',32258.),('ligand_triplet_energy_cm-1',25638.),('ligand_singlet_triplet_gap_cm-1',6620.),('mn_excited_term_energy_cm-1',23256.)],1):
        f=template.copy();f.update(fact_id=f'PRIMARY_DPEPO_ENERGY_{i}',entity_id='LIGAND:DPEPO_shared_reference',structure_id='',material_id='DPEPO_shared_reference',property=prop,value=value,
            unit='cm-1',raw_value=str(value),raw_unit='cm-1',value_kind='reported_derived',emission_channel='',channel_status='',phase='',
            temperature_K='',temperature_text='',excitation_nm='',monitoring_nm='',sample_state='',lifetime_regime='not_applicable',condition_scope='shared_ligand_or_estimated_term_reference',
            source_file='00_raw/literature/c4dt03694h.pdf',pdf_page='5',locator='DPEPO energy-transfer discussion, Table2/Fig4 page',evidence=page_norm,evidence_json='',
            definition='Author-derived shared sensitizer/term energy; not an independent per-crystal experimental label.',potential_target_leakage='spectroscopy-derived shared reference, not a candidate-CIF feature',
            notes='Applies as contextual reference to compounds 1–3; stored once, not replicated as three independent labels. Mn term is an estimated 4A1/4E(G) energy, not the emission energy.')
        facts.append(f)
    additional_path=ROOT/'04_models/research_exploration/additional_primary_facts.json'
    additional=json.loads(additional_path.read_text())
    for r in additional:
        text=' '.join((ROOT/r['source_text_path']).read_text().split('\f')[r['pdf_page']-1].split())
        if r['evidence'] not in text:raise ValueError('Additional primary fact quote missing: '+r['fact_id'])
        sid=r['structure_id'];f=template.copy();f.update(r)
        f.update(entity_id=entity(sid),material_id='',value_kind='reported_measurement',emission_channel='mn',channel_status='author_assigned_Mn_emission',
            lifetime_regime='reported_us_ms' if r['property']=='lifetime' else 'not_applicable',temperature_K='',sample_state='solid',phase=registry.loc[sid,'space_group'],
            source_doi=registry.loc[sid,'doi'].lower(),site_label='',evidence_level='primary_table_visual_and_text_review',evidence_json='',
            condition_scope='property_specific_primary_text_and_footnotes',definition='Author-reported value in exact native unit; property-specific conditions only.',
            potential_target_leakage='not_as_input_to_its_own_target',notes=r['note'],locator='Primary table/body/footnotes, PDF page '+str(r['pdf_page']))
        facts.append(f)
    protocol_path=ROOT/'04_models/research_exploration/series_condition_reviews.json'
    protocols=json.loads(protocol_path.read_text())
    canonical_by_id={r['measurement_id']:r for r in canonical}
    facts_by_id={f['fact_id']:f for f in facts};condition_rows=[]
    core_conditions=['temperature_K','temperature_text','excitation_nm','monitoring_nm','sample_state']
    for f in facts:
        original=canonical_by_id.get(f['fact_id'],{})
        f.update(method=original.get('method',''),atmosphere=original.get('atmosphere',''),protocol_id='',condition_evidence_json='[]')
    for protocol in protocols:
        for evidence in protocol['evidence']:
            page=' '.join((ROOT/evidence['source_text_path']).read_text().split('\f')[evidence['pdf_page']-1].split())
            if ' '.join(evidence['quote'].split()) not in page:raise ValueError('Condition evidence quote missing: '+protocol['review_id'])
        for fid in protocol['fact_ids']:
            f=facts_by_id[fid];before={k:f[k] for k in core_conditions}
            f.update(protocol['updates']);f['protocol_id']=protocol['review_id'];f['condition_evidence_json']=json.dumps(protocol['evidence'],ensure_ascii=False)
            after={k:f[k] for k in core_conditions}
            condition_rows.append(dict(fact_id=fid,series_id=protocol['series_id'],protocol_id=protocol['review_id'],
                property=f['property'],structure_id=f['structure_id'],before_json=json.dumps(before),after_json=json.dumps(after),
                method=f['method'],atmosphere=f['atmosphere'],temperature_comparability=protocol['comparable_temperature'],
                channel_context=protocol['channel'],remaining=protocol['remaining'],evidence_json=f['condition_evidence_json']))
            changed=any((float(before[k])!=float(after[k]) if before[k]!='' and after[k]!='' else (before[k]!='')!=(after[k]!=''))
                if k in {'temperature_K','excitation_nm','monitoring_nm'} else str(before[k])!=str(after[k]) for k in core_conditions)
            if changed:
                first=protocol['evidence'][0]
                recoveries.append(dict(fact_id=fid,before_json=json.dumps(before),after_json=json.dumps(after),source_file=first['source_file'],
                    pdf_page=first['pdf_page'],evidence='; '.join(e['quote'] for e in protocol['evidence'])))
    pd.DataFrame(recoveries).to_csv(OUT/'condition_recoveries.csv',index=False)
    pd.DataFrame(condition_rows).to_csv(OUT/'series_condition_review.csv',index=False)
    fact=pd.DataFrame(facts)
    source_hashes={p:sha256_file(ROOT/p) for p in sorted(set(fact.source_file))}
    fact['source_file_sha256']=fact.source_file.map(source_hashes)
    fact.to_csv(OUT/'facts_long.csv',index=False)
    reference_links=[]
    for sid in ['7033488','7033489','7033490']:
        for fid in fact.loc[fact.entity_id=='LIGAND:DPEPO_shared_reference','fact_id']:
            reference_links.append(dict(entity_id=entity(sid),reference_fact_id=fid,
                relation='shared_ligand_or_estimated_term_context',independent_structure_label=False,
                condition_match='not_asserted',source_doi='10.1039/c4dt03694h'))
    pd.DataFrame(reference_links).to_csv(OUT/'material_reference_links.csv',index=False)
    # Wide material matrix preserves sets of values, fact IDs and condition keys.
    material_rows=[];properties=sorted(set(fact.property))
    for eid,data in fact.groupby('entity_id',sort=True):
        sid=data.structure_id.iloc[0];mids=[k for k,v in material_map.items() if entity(v,k)==eid]
        row=dict(entity_id=eid,structure_id=sid,seed_material_ids_json=json.dumps(mids),source_dois_json=json.dumps(sorted(set(data.source_doi))),
            phase_labels_json=json.dumps(sorted(set(data.phase))),cif_path=registry.loc[sid,'cif_path'] if sid else '',
            family_id=family.loc[sid,'family_id'] if sid in family.index else '',structure_status='linked_reviewed_CIF' if sid else 'shared_ligand_reference' if eid.startswith('LIGAND:') else 'CIF_missing_keep_material_identity',
            graph_id=path_to_key.get(registry.loc[sid,'cif_path'],'') if sid else '')
        for prop in properties:
            d=data[data.property==prop];row[prop+'__n_facts']=len(d);row[prop+'__fact_ids_json']=json.dumps(d.fact_id.tolist());row[prop+'__values_json']=json.dumps(d.value.tolist())
        material_rows.append(row)
    pd.DataFrame(material_rows).to_csv(OUT/'material_matrix.csv',index=False)
    site_rows=[];struct_rows=[]
    for m in models:
        key=m['structure_key'];r=raw_by_key[key];g=geometry_summary(r)
        struct_rows.append({k:v for k,v in m.items() if k not in {'target_values','legacy_assigned_properties','verified_optical_record_ids','reviewed_target_record_ids'}}|g|dict(
            graph_quality=graph_meta.loc[key,'quality_tier'],has_reviewed_facts=any(x.get('graph_id')==key for x in material_rows),
            aggregation='ASU occupancy-weighted contact proxies; not a full-cell site multiplicity average'))
        for s in r.get('metal_sites',[]):
            if s['element']!='Mn':continue
            ds=np.asarray(s['bond_lengths_A']);var=float(np.mean(((ds-ds.mean())/ds.mean())**2)) if len(ds) else None
            site_rows.append(dict(graph_id=key,cif_path=r['path'],cif_site_label=s['site'],occupancy=s['occupancy'],coordination_proxy=s['coordination_proxy'],
                ligand_elements_json=json.dumps(s['ligand_elements']),bond_lengths_A_json=json.dumps(s['bond_lengths_A']),angles_deg_json=json.dumps(s['angles_deg']),
                tau4=s.get('tau4'),angle_variance_sum_over_5_deg2=s.get('angle_variance_sum_over_5_deg2'),quadratic_relative_bond_variance=var,
                definition='1/n sum(((d-d_mean)/d_mean)^2) over all contact-proxy distances; not presumed identical to reported Delta_d',quality_tier=graph_meta.loc[key,'quality_tier']))
    struct=pd.DataFrame(struct_rows)
    for col in struct.columns:
        if struct[col].map(lambda v:isinstance(v,(list,dict))).any():struct[col]=struct[col].map(lambda v:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v)
    struct.to_csv(OUT/'structure_matrix.csv',index=False);pd.DataFrame(site_rows).to_csv(OUT/'mn_site_descriptors.csv',index=False)
    optical=fact[fact.property.isin(OPTICAL)].copy()
    optical['graph_id']=optical.structure_id.map(lambda sid:path_to_key.get(registry.loc[sid,'cif_path'],'') if sid else '')
    indexed_structure=struct.set_index('structure_key')
    for feature in ['graph_quality','mn_contact_mean','mn_contact_max','mn_distance_mean_A','mn_distance_sd_A','mn_angle_variance_mean','mn_tau4_mean',
        'mn_asu_sites','diffraction_temperature_K','density_g_cm3','volume_A3','volume_per_occupied_atom_A3','space_group_number']:
        optical[feature]=optical.graph_id.map(indexed_structure[feature].to_dict())
    optical['optical_minus_diffraction_temperature_K']=pd.to_numeric(optical.temperature_K,errors='coerce')-pd.to_numeric(optical.diffraction_temperature_K,errors='coerce')
    property_by_id=dict(zip(fact.fact_id,fact.property))
    for prop in properties:
        if prop in OPTICAL:continue
        def context_ids(eid):
            own=fact[(fact.entity_id==eid)&(fact.property==prop)].fact_id.tolist()
            shared=[r['reference_fact_id'] for r in reference_links if r['entity_id']==eid and property_by_id[r['reference_fact_id']]==prop]
            return json.dumps(own+shared)
        optical['context_'+prop+'_fact_ids_json']=optical.entity_id.map(context_ids)
    optical['context_join_policy']='Material-level references only; never asserts same temperature/excitation/sample or a strict paired measurement.'
    optical.to_csv(OUT/'observation_matrix.csv',index=False)
    claims=[]
    word_raw={'CEJ2026_Y1':['577 nm','39%','3.51 ms','70 nm','1.61e-4','115.95 deg²','0.58','34.42 meV','2.53 eV','626.43 cm-1','3410.34 cm-1'],
        'CC2024_form2':['555 nm','99.8%','236.1 ms','68 nm','1.4e-5','22.32 deg²','37.4','NA','NA','NA','NA']}
    def claim(material,field,raw,corrected,status,ids,note):claims.append(dict(material_id=material,field=field,word_value=raw,accepted_value=corrected,status=status,fact_ids=';'.join(ids),note=note))
    for mid in ['CEJ2026_Y1','CC2024_form2']:
        for column,prop in enumerate(['emission_nm','plqy_pct','lifetime','fwhm_nm','bond_length_distortion','bond_angle_variance_deg2','huang_rhys_S','thermal_fit_energy_meV','dft_gap_eV','racah_B_cm-1','racah_C_cm-1']):
            eid=entity(material_map[mid],mid);d=fact[(fact.entity_id==eid)&(fact.property==prop)]
            status='verified_with_primary_source' if len(d) else 'missing_not_filled'
            note=DEFINITIONS.get(prop,'Primary optical measurement; see per-fact conditions.')
            if mid=='CC2024_form2' and prop=='lifetime':status='corrected_word_unit';raw='236.1 ms';correct='236.1 µs (primary Fig.2b); Table S4 236.06 µs rounding'
            elif mid=='CC2024_form2' and prop in ['bond_length_distortion','bond_angle_variance_deg2']:
                status='site_specific_not_material_scalar';raw='1.4e-5' if prop=='bond_length_distortion' else '22.32 deg²';correct=json.dumps(d.value.tolist())+' across reported Mn1/Mn2/Mn3';note+=' CIF-to-table site labels not assumed equivalent.'
            else:raw=word_raw[mid][column];correct=(json.dumps(d.value.tolist())+' '+','.join(sorted(set(d.unit)))) if len(d) else 'missing'
            claim(mid,prop,raw,correct,status,d.fact_id.tolist(),note)
    for material,raw_values in [('CEJ2026_Y2',['577 nm','21%','3.49 ms','71 nm','1.05e-4','115.88 deg²']),
        ('CEJ2026_Y3',['570 nm','75%','0.44 ms','63 nm','3.56e-4','96.16 deg²']),('CEJ2026_Y4',['570 nm','48%','0.43 ms','63 nm','2.08e-4','84.34 deg²'])]:
        for prop,raw_value in zip(['emission_nm','plqy_pct','lifetime','fwhm_nm','bond_length_distortion','bond_angle_variance_deg2'],raw_values):
            d=fact[(fact.entity_id==entity(material_map[material],material))&(fact.property==prop)]
            claim(material,'embedded_Table1_'+prop,raw_value,json.dumps(d.value.tolist())+' '+','.join(sorted(set(d.unit))),
                'rounded_alternate_not_new_observation' if material=='CEJ2026_Y3' and prop=='plqy_pct' else 'verified_with_primary_Table1',d.fact_id.tolist(),'Word table checked against primary Table 1; no extra duplicate label is added.')
    for material,sid in material_map.items():
        if material.startswith('CEJ2026_Y'):
            claim(material,'CCDC_identity',sid,sid,'CIF_identity_and_source_verified',[],'Original supplied CIF SHA256 and CCDC/source identity match the reviewed structure.')
    claim('CC2024_form2','CIF_identity','d4cc04300f2_suppl','CCDC 2376248 / COD 7133836','reviewed_exact_structure_alias',[],'Distinct polymorph 2; never relink polymorph 1 values to this CIF.')
    claim('CC2024_form2','Table_S4_wavelength_header','lambda_ex above 525/555 nm','emission peaks 525/555 nm, NOT excitation settings','header_conflicts_with_primary_PL_figure',['RV20261101_036','RV20261101_042'],'Primary Fig.2 spectra/decays identify these as emission wavelengths; do not fill excitation from table header.')
    claim('CC2024_form2','crystal_field_Dq_over_B','NA for B/C does not describe Dq/B','Dq/B = 0.564; B and C remain missing','additional_primary_parameter',['RV20261101_047'],'Retain Dq/B convention; no conversion to 10Dq/B.')
    claim('CEJ2026_Y3','PLQY_table_rounding','75% in embedded Table 1','74.5% primary abstract/conclusion; 75% rounded table','rounded_alternate_not_new_observation',['RV20261101_015'],'Keep existing canonical 74.5%; source variants are not additional independent labels.')
    pd.DataFrame(claims).to_csv(OUT/'word_claim_review.csv',index=False)
    coverage=[]
    for prop,d in fact.groupby('property'):
        coverage.append(dict(property=prop,facts=len(d),materials=d.entity_id.nunique(),linked_CIF_materials=d[d.structure_id!=''].entity_id.nunique(),
            value_kinds_json=json.dumps(d.value_kind.value_counts().to_dict()),site_facts=int((d.site_label!='').sum())))
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    schema=dict(fact_properties=properties,definitions=DEFINITIONS,missing='empty/null, never zero-filled',
        normalized_units={prop:sorted(set(fact.loc[fact.property==prop,'unit'])) for prop in properties},
        unit_notes='Legacy property key plqy_pct stores normalized fractions, not percent numbers; use the unit column. Lifetime is normalized to seconds. Raw values and raw units are retained.',
        training_policy='No automatic use of spectral fit parameters as inputs for predicting the same spectrum. No source identity / target inverse features.',
        joins='Facts may share a material without sharing optical conditions. Wide matrix stores sets/IDs, not averaged targets. material_reference_links.csv connects shared ligand references without cloning independent structure labels.',
        geometry='Raw CIF/contact proxies in separate fields; reported bond distortions and fitted electronic/vibration quantities retain their own definitions.',
        site_policy='Multiple site descriptors are not independent optical samples; table-site to CIF-site atom mapping remains unresolved unless independently proven.',
        computational_labels='Author DFT gap remains a computed band-gap task, not a luminescence truth or a newly run calculation.')
    dump(OUT/'schema.json',schema)
    usage=[]
    for prop in properties:
        optical_property=prop in OPTICAL
        usage.append(dict(property=prop,allowed_as_own_target_input=False,can_be_auxiliary_target=not optical_property,
            native_task='experimental_optical_property' if optical_property else 'computed_band_gap' if prop=='dft_gap_eV' else 'reported_derived_physics_parameter',
            available_from_candidate_CIF_alone=False,policy='Separate source/definition/conditions; missing-label tasks use only observed labels; no inverse-emission or same-spectrum fit leakage.'))
    pd.DataFrame(usage).to_csv(OUT/'training_usage.csv',index=False)
    evidence_dir=OUT/'evidence';evidence_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(WORD) as archive:
        for name in archive.namelist():
            if name.startswith('word/media/'):(evidence_dir/Path(name).name).write_bytes(archive.read(name))
    electronic={'crystal_field_10Dq_cm-1','crystal_field_Dq_over_B','racah_B_cm-1','racah_C_cm-1','dft_gap_eV','optical_gap_eV'}
    vibration={'huang_rhys_S','phonon_fit_energy_meV'}
    own_e=set(fact.loc[(fact.structure_id!='')&fact.property.isin(electronic),'entity_id'])
    own_v=set(fact.loc[(fact.structure_id!='')&fact.property.isin(vibration),'entity_id'])
    own_o=set(optical.loc[optical.structure_id!='','entity_id'])
    summary=dict(structure_rows=len(struct),mn_sites=len(site_rows),material_entities=len(material_rows),facts=len(fact),optical_facts=len(optical),
        own_electronic_and_vibration_and_optical_CIF_entities=len(own_e&own_v&own_o),
        complete_chain_definition='At least one own electronic field (10Dq,Dq/B,B,C,optical/DFT gap), one S/phonon fit, optical fact and linked CIF; shared ligand references excluded. This is material coverage, not matched experimental conditions.',
        source_types=fact.value_kind.value_counts().to_dict(),properties=len(properties),primary_quote_checks=len(quote_checks),all_quotes_located=all(quote_checks),
        canonical_optical_count=len(canonical),seed_optical_duplicates_not_readded=sum(r['record_id'] in included for r in seed['records']),
        added_SI_image_site_distortions=4,added_primary_optical_facts=5+len(additional),shared_electronic_reference_facts=4,shared_reference_links=len(reference_links),property_specific_condition_recoveries=len(recoveries),
        reviewed_series_protocols=len(protocols),observations_with_series_protocol_review=len(condition_rows),word_claims=len(claims),coverage=coverage)
    dump(OUT/'summary.json',summary)
    inputs=[SEED,TARGETS,WORD,SCREEN/'all_cifs.json',SCREEN/'modeling_features.jsonl',ROOT/'03_features/crystal_ml/structures.csv',ROOT/'03_features/reviewed_material_families.csv',dpepo_text,ROOT/'00_raw/literature/c4dt03694h.pdf',additional_path,Path(__file__)]+[ROOT/s['pdf_path'] for s in sources.values() if s.get('pdf_path')]+[ROOT/r['source_file'] for r in additional]+[ROOT/r['source_text_path'] for r in additional]
    inputs += [protocol_path]+[ROOT/e['source_text_path'] for p in protocols for e in p['evidence']]+[ROOT/e['source_file'] for p in protocols for e in p['evidence']]
    inputs += [ROOT/p for p in source_hashes]+[ROOT/p for p in sorted(set(fact.source_text_path)) if p]
    dump(OUT/'manifest.json',dict(input_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in inputs},output_sha256={str(p.relative_to(OUT)):sha256_file(p) for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json'}))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
