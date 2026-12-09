#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply the evidence review of the frozen 89 structures / 589 historical links.

The decision file contains the scientific judgments; this script checks their
coverage, traces quotations to local pages, applies corrections, and exports
condition-specific targets. No formula-based selection or cross-condition average.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import zipfile

from idem import atomic_write_text

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / '04_models/audits/structure_property_review'
COL = ROOT / '03_curated/collected'
TARGET = COL / 'reviewed_structure_properties.csv'
CORE = {'emission_nm', 'plqy_pct', 'lifetime', 'fwhm_nm'}
CONDITIONS = ['temperature_value', 'temperature_unit', 'temperature_text',
              'excitation_nm', 'monitoring_nm', 'sample_state', 'atmosphere',
              'solvent', 'concentration', 'method', 'emission_assignment',
              'lifetime_component']
SOURCE_CACHE = {}


def read_csv(path):
    reader = csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig').replace('\x00', ' ')))
    return list(reader), reader.fieldnames


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
    writer.writeheader()
    writer.writerows({k: '' if v is None else str(v).replace('\x00',' ') for k, v in r.items()} for r in rows)
    atomic_write_text(str(path), buf.getvalue())


def dump(path, data):
    atomic_write_text(str(path), json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def norm(text):
    return ' '.join(text.replace('\x00',' ').split())


def source_info(file):
    if file in SOURCE_CACHE:
        return SOURCE_CACHE[file]
    pdf = ROOT / file
    txt = ROOT / '02_extracted/pdf_text' / (pdf.stem + '.txt')
    text = txt.read_text(errors='replace') if txt.exists() else ''
    pages = text.split('\f')
    dois = re.findall(r'10\.\d{4,9}/[^\s<>"\]]+', text[:14000], re.I)
    dois = [d.rstrip('.,;:)†‡').lower() for d in dois if not d.endswith('/')]
    info = dict(pdf_path=file, pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
                text_path=str(txt.relative_to(ROOT)), text_sha256=hashlib.sha256(txt.read_bytes()).hexdigest() if txt.exists() else '',
                doi_candidates=list(dict.fromkeys(dois)), text=text, pages=pages)
    SOURCE_CACHE[file] = info
    return info


def locate_quote(row, override):
    info = source_info(row['source_file'])
    quote = override.get('evidence_quote', row.get('rt_evidence_quote', ''))
    needle = norm(quote)
    hits = [i + 1 for i, p in enumerate(info['pages']) if needle and needle in norm(p)]
    old_page = int(float(row.get('page') or 0))
    page = min(hits, key=lambda n: abs(n-old_page)) if hits else None
    context = ''
    if page:
        text = norm(info['pages'][page-1])
        pos = text.find(needle)
        context = text[max(0, pos-350):pos+len(needle)+500]
    return dict(quote_verified=bool(hits), evidence_quote=quote, evidence_pages=hits,
                evidence_page=page, evidence_context=context)


def normalize_value(row):
    value = float(row['value_raw'])
    prop, unit = row['property'], row['unit_raw'].replace('µ', 'μ')
    if prop == 'plqy_pct':
        si, si_unit = value / 100, 'fraction'
        row.update(value_pct=str(value), value_normalized=str(si), unit_normalized='fraction')
    elif prop in {'lifetime', 'radioluminescence_lifetime'}:
        scales = {'s': 1., 'ms': 1e-3, 'μs': 1e-6, 'us': 1e-6, 'ns': 1e-9, 'ps': 1e-12}
        if unit not in scales:
            return None, '', False
        si, si_unit = value * scales[unit], 's'
        row.update(value_normalized=format(si*1e9, '.12g'), unit_normalized='ns')
    else:
        si, si_unit = value, unit
        row.update(value_normalized=str(value), unit_normalized=unit)
    row.update(value_si=format(si, '.12g'), unit_si=si_unit)
    return si, si_unit, True


def apply_review(original, structures, decisions):
    row = original.copy()
    mid, old_sid = row['measurement_id'], row['structure_id']
    review = decisions['structures'][old_sid]
    override = decisions['measurements'].get(mid, {})
    evidence = locate_quote(original, override)
    source = source_info(row['source_file'])
    same_source = Path(row['source_file']).name in review['confirmed_sources']
    status = 'verified_exact' if review['decision']=='reviewed' and same_source else review['decision']
    if review['decision']=='reviewed' and not same_source:
        status = 'needs_structure_evidence'
    for field in CONDITIONS:
        row[field] = ''
    row.update(cond_id='', cond_scope='reviewed_record', cond_confidence='unknown', cond_evidence='', temp_variable='')
    row['sp_original_structure_id'] = old_sid
    row['sp_original_compound_id'] = original.get('compound_id','')
    row['sp_candidate_structure_ids'] = old_sid
    row['sp_original_conditions'] = json.dumps({k:original.get(k,'') for k in CONDITIONS}, ensure_ascii=False)
    row['sp_original_property'] = original['property']
    row['sp_original_unit_raw'] = original['unit_raw']
    row['sp_value_kind'] = 'reported_measurement'
    row['sp_value_relation'] = '='
    row['sp_phase'] = override.get('phase', structures[old_sid].get('space_group',''))
    row['sp_review_note'] = review['note']
    notes = original.get('rt_notes','')
    # Explicit old notes are hints; quotations and reviewed decisions remain visible.
    if re.search(r'DFT|TDDFT|计算带隙|非实验', notes, re.I):
        row['sp_value_kind'] = 'calculated'
    if re.search(r'文献引用|引用文献值|综述转引|引文值|非本文新数据', notes):
        row['sp_value_kind'] = 'secondary_report'
    if '对映体对' in original.get('rt_paper_compound','') or '共用发射峰' in original.get('rt_paper_compound',''):
        status = 'multi_candidate'
    for field in CONDITIONS + ['property','unit_raw','value_raw']:
        if field in override:
            row[field] = '' if override[field] is None else str(override[field])
    if 'temperature_K' in override:
        row['temperature_value'] = '' if override['temperature_K'] is None else str(override['temperature_K'])
        row['temperature_unit'] = 'K' if row['temperature_value'] else ''
    if 'value_kind' in override:
        row['sp_value_kind'] = override['value_kind']
    row['sp_value_relation'] = override.get('value_relation','=')
    status = override.get('link_status', status)
    if override.get('note'):
        row['sp_review_note'] += ' ' + override['note']
    row['sp_paper_compound'] = override.get('target_material_label', row.get('rt_paper_compound',''))
    sid = override.get('target_structure_id', old_sid)
    row['sp_candidate_space_group'] = structures[sid or old_sid].get('space_group','')
    row['sp_phase'] = override.get('phase', structures[sid]['space_group'] if status=='verified_exact' and sid else '')
    row['structure_id'] = sid if status=='verified_exact' else ''
    if sid:
        row['sp_candidate_structure_ids'] = sid
    if status=='verified_exact' and sid!=old_sid:
        row['compound_id'] = structures[sid]['compound_id']
        row['rt_compound_formula'] = structures[sid]['formula']
    row['sp_review_status'] = status
    row['sp_source_doi'] = structures[sid or old_sid]['doi'].lower() if same_source or status=='verified_exact' else (source['doi_candidates'][0] if source['doi_candidates'] else '')
    row['doi'] = row['sp_source_doi']
    row['sp_source_pdf_sha256'] = source['pdf_sha256']
    row['sp_source_text_path'] = source['text_path']
    row['sp_evidence_pages'] = ';'.join(map(str,evidence['evidence_pages']))
    row['sp_quote_verified'] = '1' if evidence['quote_verified'] else '0'
    row['sp_evidence_context'] = evidence['evidence_context']
    row['sp_evidence_quote'] = evidence['evidence_quote']
    row['sp_evidence_recovery_note'] = override.get('evidence_recovery_note','')
    row['sp_evidence_image'] = override.get('evidence_image','')
    if evidence['evidence_page']:
        row['page'] = str(evidence['evidence_page'])
    kind = row['sp_value_kind']
    if kind=='measurement_condition':
        row['value_status'] = 'condition_only'
    elif kind=='calculated':
        row['value_status'] = 'calculated'
    elif kind=='source_conflict':
        row['value_status'] = 'pending_page_check'
    elif kind in {'lower_bound','range_endpoint','rounded_summary'}:
        row['value_status'] = 'reported_bound' if kind!='rounded_summary' else 'reported_summary'
    value, unit, valid = normalize_value(row)
    if row['property'] in {'excitation_setting_nm','monitoring_nm'}:
        row['value_status'] = 'condition_only'
        row['excitation_nm' if row['property']=='excitation_setting_nm' else 'monitoring_nm'] = row['value_raw']
    if row['property']=='lifetime':
        row['qc_flags'] = ('lifetime_component' if row.get('lifetime_component','').startswith('tau') else 'lifetime_reported')
    row['structure_link_rule'] = 'evidence_review' if row['structure_id'] else 'review_no_exact_phase_link'
    row['structure_link_note'] = row['sp_review_note']
    row['reviewer'] = 'structure-property-review-20261101'
    row['sp_condition_status'] = 'partial_or_unspecified'
    row['sp_condition_evidence'] = override.get('condition_evidence','')
    if any(row.get(k) for k in CONDITIONS):
        row['cond_confidence'] = 'explicit_fields_only'
        row['sp_condition_evidence'] = row['sp_condition_evidence'] or evidence['evidence_context']
    # No measured peak is inferred solely from a monitoring wavelength or setting.
    number = str(float(row['value_raw'])).rstrip('0').rstrip('.')
    value_visible = bool(re.search(r'(?<!\d)'+re.escape(number)+r'(?:\.0+)?(?!\d)', evidence['evidence_context'])) if number else False
    core = row['property'] in CORE
    component = row.get('lifetime_component','').startswith('tau')
    eligible = status=='verified_exact' and core and kind=='reported_measurement' and valid and evidence['quote_verified'] and value_visible and not component
    row['sp_target_eligible'] = '1' if eligible else '0'
    reasons=[]
    if status!='verified_exact': reasons.append(status)
    if not core: reasons.append('not_core_optical_target')
    if kind!='reported_measurement': reasons.append(kind)
    if not evidence['quote_verified']: reasons.append('quote_not_found')
    if not value_visible: reasons.append('value_not_in_local_context')
    if component: reasons.append('decay_component_not_average')
    row['sp_target_exclusion'] = ';'.join(reasons)
    return row


def import_seed(rows, structures, struct_fields, compounds, comp_fields):
    """Reuse the already reviewed supplied-paper records; preserve their identifiers."""
    seed=json.loads((COL/'verified_literature/dataset.json').read_text())
    sources={s['source_id']:s for s in seed['sources']}
    materials={m['material_id']:m for m in seed['materials']}
    seed_structs={s['structure_id']:s for s in seed['structures']}
    existing_sids={s['structure_id']:s for s in structures}
    existing_cids={c['compound_id'] for c in compounds}
    for s in seed['structures']:
        sid=s['cod_id'] or s['structure_id']
        if sid in existing_sids:
            continue
        material=materials[s['material_id']]
        cid='MN-RV-'+s['material_id']
        new={k:'' for k in struct_fields}
        canonical=ROOT/'01_structures/cifs'/('CCDC_'+s['ccdc_id']+'.cif')
        if not canonical.exists():os.link(ROOT/s['cif_path'],canonical)
        new.update(structure_id=sid,compound_id=cid,doi=sources[material['source_id']]['doi'],
                   paper_compound_id=material['paper_label'],formula=s['formula_cif'],ccdc_id=s['ccdc_id'],
                   cif_path=str(canonical.relative_to(ROOT)),structure_temperature=str(s['structure_temperature_K']),
                   space_group=s['space_group'],phase=material['phase'],structure_source='supplied_CCDC_CIF',review_status='identity_reviewed')
        structures.append(new);existing_sids[sid]=new
        if cid not in existing_cids:
            c={k:'' for k in comp_fields};c.update(compound_id=cid,formula=s['formula_cif'],n_cif='1',cifs=sid,has_structure='True',n_papers='1')
            compounds.append(c);existing_cids.add(cid)
    # Previous runs may already have registered a supplied CIF under its source path.
    for s in seed['structures']:
        sid=s['cod_id'] or s['structure_id']
        if s['cod_id']:
            continue
        canonical=ROOT/'01_structures/cifs'/('CCDC_'+s['ccdc_id']+'.cif')
        if not canonical.exists():os.link(ROOT/s['cif_path'],canonical)
        existing_sids[sid]['cif_path']=str(canonical.relative_to(ROOT))
        archive=COL/'cifs'/existing_sids[sid]['compound_id']/(sid+'.cif')
        archive.parent.mkdir(parents=True,exist_ok=True)
        if not archive.exists():os.link(canonical,archive)
    ids={r['measurement_id'] for r in rows}
    for record in seed['records']:
        if record['property'] not in {'emission_peak_nm','fwhm_nm','plqy_fraction','lifetime_s'} or record['value_kind']!='reported_measurement':
            continue
        if record['record_id'] in ids:
            continue
        material=materials[record['material_id']];source=sources[record['source_id']]
        st=seed_structs.get(record['structure_id'],{})
        sid=st.get('cod_id') or (st.get('structure_id') if st else '')
        prop={'emission_peak_nm':'emission_nm','plqy_fraction':'plqy_pct','lifetime_s':'lifetime','fwhm_nm':'fwhm_nm'}[record['property']]
        value=record['value_normalized']
        raw=value*100 if prop=='plqy_pct' else value if prop!='lifetime' else value*1e6
        unit='%' if prop=='plqy_pct' else 'μs' if prop=='lifetime' else 'nm'
        row=dict(measurement_id=record['record_id'],compound_id=existing_sids[sid]['compound_id'] if sid else '',
            structure_id=sid or '',sample_id=record['material_id'],property=prop,value_raw=str(raw),unit_raw=unit,
            source_file=source['pdf_path'],doi=source['doi'],page=str(record['pdf_page']),page_table_figure=record['locator'],
            temperature_value='' if record['temperature_K'] is None else str(record['temperature_K']),temperature_unit='K' if record['temperature_K'] is not None else '',
            temperature_text=record.get('temperature_text') or '',excitation_nm=record['excitation_nm'],monitoring_nm=record['monitoring_nm'],
            sample_state=record['sample_state'],atmosphere='',solvent='',concentration='',method='',emission_assignment='',lifetime_component='',
            rt_paper_compound=material['paper_label'],rt_compound_formula=material['formula_reported'],rt_evidence_quote=record['evidence_quote'],
            value_status='assigned',reviewer='supplied-paper-primary-review-20261101',
            sp_phase=material['phase'],sp_paper_compound=material['paper_label'],sp_value_kind='reported_measurement',sp_value_relation='=',
            sp_review_status='verified_exact' if sid else 'needs_phase_cif',sp_target_eligible='1' if sid else '0',
            sp_target_exclusion='' if sid else 'needs_phase_cif',sp_review_note=record['notes'],
            sp_source_doi=source['doi'],sp_source_pdf_sha256=source['pdf_sha256'],sp_source_text_path=source['text_path'],
            sp_evidence_context=record['evidence_quote'],sp_quote_verified='visual_and_text_review',sp_evidence_pages=str(record['pdf_page']),
            sp_evidence_image=record.get('evidence_image_path') or '',sp_condition_status='partial_or_unspecified',
            structure_link_rule='primary_review' if sid else 'review_no_exact_phase_link',dedup_role='primary',qc_flags='lifetime_reported' if prop=='lifetime' else '')
        normalize_value(row)
        rows.append(row);ids.add(record['record_id'])


def invalidate_legacy(sids):
    """Remove reviewed labels from stale per-site/abstract shortcuts, keeping geometry."""
    files=['05_deliverables/TRAINING_SET_v2.csv','05_deliverables/reports/TRAINING_SET_v2_REPORT.md',
           '05_deliverables/mining/LIBRARY_DELTA.csv','05_deliverables/mining/LIBRARY_DELTA_V2.csv',
           '03_features/cod_labeled_pool.csv']
    archive=AUDIT/'legacy_derived_outputs.zip'
    if not archive.exists():
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for name in files:
                if (ROOT/name).exists():z.write(ROOT/name,name)
    result={}
    for name in files[2:]:
        path=ROOT/name
        rows,fields=read_csv(path)
        affected=0
        for row in rows:
            if (row.get('structure_id') or row.get('cod_id')) not in sids:
                continue
            affected+=1
            row['label_review_status']='superseded_use_reviewed_structure_properties'
            row['reviewed_data_source']='03_curated/collected/reviewed_structure_properties.csv'
            if 'emission_nm' in row:
                row['emission_nm']=''
                for key in ['err_B830','err_Bhal','abs_B830','abs_Bhal']:
                    if key in row:row[key]=''
                row['prediction_status']='legacy_calculation_not_revalidated'
            if 'has_label' in row:row['has_label']='N'
        write_csv(path,rows,list(dict.fromkeys(fields+[k for r in rows for k in r])))
        result[name]=affected
    # v2 is a superseded median-per-structure artifact, archived above in full.
    for name in files[:2]:(ROOT/name).unlink(missing_ok=True)
    return result


def main():
    original=json.loads((AUDIT/'original_589_links.json').read_text())
    decisions=json.loads((AUDIT/'review_decisions.json').read_text())
    old=original['measurements'];sids={r['structure_id'] for r in old}
    if len(old)!=589 or len(sids)!=89 or set(decisions['structures'])!=sids:
        raise SystemExit('Frozen review scope must be exactly 589 measurements and 89 structures.')
    if any(s['decision']=='pending' for s in decisions['structures'].values()):
        raise SystemExit('A structure decision is still pending.')
    if set(decisions['measurements'])-{r['measurement_id'] for r in old}:
        raise SystemExit('Decision references a measurement outside the frozen scope.')
    allrows,fields=read_csv(COL/'measurements.csv')
    structures,sfields=read_csv(COL/'structures.csv')
    compounds,cfields=read_csv(COL/'compounds.csv')
    compounds=[r for r in compounds if not r['compound_id'].startswith('SPR-M-')]
    by_sid={s['structure_id']:s for s in structures}
    # The old registry has blank space groups for modern CIF tag spellings.
    scope_paths={s['cif_path']:s for s in structures if s['structure_id'] in sids|{'1576950','7242063'}}
    parsed=json.loads((ROOT/'05_deliverables/cif_screen/all_cifs.json').read_text())
    for raw in parsed:
        for path in raw['aliases']:
            if path in scope_paths:
                s=scope_paths[path]
                if raw.get('space_group'):s['space_group']=raw['space_group']
                if raw.get('diffraction_temperature_K') is not None:s['structure_temperature']=str(raw['diffraction_temperature_K'])
                s['crystal_system']=raw.get('crystal_system','')
    sfields=list(dict.fromkeys(sfields+['crystal_system']))
    reviewed=[apply_review(r,by_sid,decisions) for r in old]
    existing_cids={r['compound_id'] for r in compounds}
    for r in reviewed:
        identity=[r['sp_source_doi'] or r['source_file'],r['sp_paper_compound'],r['sp_phase']]
        material_id='SPR-M-'+hashlib.sha256(json.dumps(identity,ensure_ascii=False).encode()).hexdigest()[:12]
        r['sp_material_id']=r['structure_id'] or material_id
        if not r['structure_id']:
            # Do not leave a wrong isomer's registry ID attached to an unlinked value.
            r['compound_id']=material_id
            if material_id not in existing_cids:
                item={k:'' for k in cfields}
                item.update(compound_id=material_id,formula=r.get('rt_compound_formula',''),n_cif='0',cifs='',has_structure='False',n_papers='1')
                compounds.append(item);existing_cids.add(material_id)
    replacements={r['measurement_id']:r for r in reviewed}
    allrows=[replacements.get(r['measurement_id'],r) for r in allrows]
    import_seed(allrows,structures,sfields,compounds,cfields)
    active=[r for r in allrows if r.get('sp_review_status')]
    duplicates=defaultdict(list)
    for r in active:
        # Keep unknown/known conditions distinct, and never merge different values.
        key=[r.get('sp_source_doi') or r['source_file'],r.get('structure_id') or r.get('sp_paper_compound'),
             r.get('sp_phase'),r['property'],r.get('value_si'),r.get('unit_si')]
        key.extend(r.get(k) or '' for k in CONDITIONS)
        duplicates[json.dumps(key,ensure_ascii=False)].append(r)
    for key,group in duplicates.items():
        ordered=sorted(group,key=lambda r:(r['measurement_id'].startswith('M'),not bool(r.get('sp_evidence_image')),r['measurement_id']))
        gid='SPR-'+hashlib.sha256(key.encode()).hexdigest()[:12]
        for i,r in enumerate(ordered):
            r.update(dup_group=gid,dedup_role='primary' if i==0 else 'repeat',n_repeats=str(len(group)),sp_duplicate_of='' if i==0 else ordered[0]['measurement_id'])
    # The supplied-paper review revisits the same DMAPH experiment, with more
    # complete conditions. Old abstract/body/download mentions are not new trials.
    dm_seed={(r['property'],r['value_si']):r for r in active
             if r['measurement_id'].startswith('RV') and r.get('structure_id')=='7133836'}
    for r in reviewed:
        if r.get('structure_id')=='7133836' and r['sp_source_doi']=='10.1039/d4cc04300f':
            canonical=dm_seed.get((r['property'],r['value_si']))
            if canonical:
                r.update(dedup_role='repeat',sp_duplicate_of=canonical['measurement_id'],dup_group=canonical['dup_group'])
                r['sp_review_note']+=' 同一篇论文的旧抽取复述，以新包原文复核记录为主，不算独立实验。'
    targets=[r for r in active if r.get('sp_target_eligible')=='1' and r.get('dedup_role')!='repeat']
    for r in active:
        condition=[r.get('sp_source_doi'),r.get('structure_id') or r.get('sp_paper_compound'),r.get('sp_phase')]+[r.get(k) or '' for k in CONDITIONS]
        cid='SPR-C-'+hashlib.sha256(json.dumps(condition,ensure_ascii=False).encode()).hexdigest()[:12]
        r.update(cond_id=cid,condition_id=cid,cond_scope='reviewed_record',cond_evidence=r.get('sp_condition_evidence',''),
                 band_id='SPR-B-'+hashlib.sha256((str(r.get('emission_assignment',''))+'|'+str(r.get('monitoring_nm',''))).encode()).hexdigest()[:8])
    # Master IDs and untouched measurements are preserved.
    if len({r['measurement_id'] for r in allrows})!=len(allrows):
        raise SystemExit('Duplicate measurement IDs detected.')
    write_csv(COL/'measurements.csv',allrows,list(dict.fromkeys(fields+[k for r in active for k in r])))
    write_csv(COL/'structures.csv',structures,sfields)
    write_csv(COL/'compounds.csv',compounds,cfields)
    write_csv(AUDIT/'reviewed_links.csv',reviewed)
    write_csv(TARGET,targets)
    unresolved=[r for r in active if r['sp_review_status']!='verified_exact' or r['sp_value_kind']=='source_conflict']
    write_csv(AUDIT/'follow_up_queue.csv',unresolved)
    pending,pending_fields=read_csv(COL/'pending_unassigned.csv')
    pending=[r for r in pending if r.get('measurement_id') not in replacements]
    pending.extend(r for r in active if r['value_status']=='pending_page_check')
    write_csv(COL/'pending_unassigned.csv',pending,list(dict.fromkeys(pending_fields+[k for r in pending for k in r])))
    conditions,condition_fields=read_csv(COL/'conditions.csv')
    conditions=[r for r in conditions if not r['condition_id'].startswith('SPR-C-')]
    by_condition=defaultdict(list)
    for r in active:by_condition[r['cond_id']].append(r)
    for cid,rr in sorted(by_condition.items()):
        r=rr[0];item={k:'' for k in condition_fields}
        item.update(condition_id=cid,pdf=r['source_file'],page=r['page'],compound_id=r.get('compound_id',''),
                    sample_state=r.get('sample_state',''),atmosphere=r.get('atmosphere',''),solvent=r.get('solvent',''),
                    concentration=r.get('concentration',''),temperature_K=r.get('temperature_value',''),
                    temperature_text=r.get('temperature_text',''),evidence_status='explicit_fields_only',
                    excitation_nm=r.get('excitation_nm',''),monitoring_nm=r.get('monitoring_nm',''),scope='reviewed_record',n_measurements=str(len(rr)))
        conditions.append(item)
    write_csv(COL/'conditions.csv',conditions,list(dict.fromkeys(condition_fields+['temperature_text','evidence_status'])))
    structure_audit=[]
    for sid in sorted(sids):
        rr=[r for r in reviewed if r['sp_original_structure_id']==sid]
        s=by_sid[sid];review=decisions['structures'][sid]
        structure_audit.append(dict(structure_id=sid,formula=s['formula'],cif_path=s['cif_path'],cif_sha256=hashlib.sha256((ROOT/s['cif_path']).read_bytes()).hexdigest(),
            cif_doi=s['doi'],cif_space_group=s['space_group'],diffraction_temperature_K=s['structure_temperature'],
            decision=review['decision'],note=review['note'],historical_rows=len(rr),
            retained_exact_links=sum(r['sp_review_status']=='verified_exact' for r in rr),
            eligible_target_rows=sum(r['structure_id']==sid for r in targets),
            source_files=sorted({r['source_file'] for r in rr}),reviewed_status_counts=dict(Counter(r['sp_review_status'] for r in rr))))
    write_csv(AUDIT/'structure_review.csv',[{**r,'source_files':';'.join(r['source_files']),'reviewed_status_counts':json.dumps(r['reviewed_status_counts'],ensure_ascii=False)} for r in structure_audit])
    sources=[{k:v for k,v in s.items() if k not in {'text','pages'}} for _,s in sorted(SOURCE_CACHE.items())]
    dump(AUDIT/'sources.json',sources)
    invalidated=invalidate_legacy(sids)
    summary=dict(review_date=decisions['review_date'],historical_structures=89,historical_measurement_links=589,
        structures_reviewed=len(structure_audit),source_files=len(sources),
        structure_decisions=dict(Counter(s['decision'] for s in structure_audit)),
        historical_link_statuses=dict(Counter(r['sp_review_status'] for r in reviewed)),
        exact_link_rows=sum(r['sp_review_status']=='verified_exact' for r in reviewed),
        removed_old_structure_links=sum(not r['structure_id'] for r in reviewed),
        reassigned_structure_rows=sum(bool(r['structure_id']) and r['structure_id']!=r['sp_original_structure_id'] for r in reviewed),
        property_corrections=sum(r['property']!=r['sp_original_property'] for r in reviewed),
        raw_unit_corrections=sum(r['unit_raw']!=r['sp_original_unit_raw'] for r in reviewed),
        unlocated_quotations=[r['measurement_id'] for r in reviewed if r['sp_quote_verified']=='0'],
        target_rows=len(targets),target_structures=len({r['structure_id'] for r in targets}),
        target_property_counts=dict(Counter(r['property'] for r in targets)),
        target_rows_with_numeric_temperature=sum(bool(r.get('temperature_value')) for r in targets),
        target_rows_with_excitation=sum(bool(r.get('excitation_nm')) for r in targets),
        invalidated_legacy_rows=invalidated,
        targets_have_partial_conditions=True,follow_up_rows=len(unresolved),
        policy='All 89 historical structures audited. Unresolved phase/identity links are quarantined, not confirmed. Targets are condition-specific reported observations; unknown conditions are empty. No cross-condition median or per-site replication.',
        structure_reviews=structure_audit)
    dump(AUDIT/'summary.json',summary)
    manifest_path=COL/'manifest.json'
    manifest=json.loads(manifest_path.read_text())
    manifest['structure_property_review']={k:v for k,v in summary.items() if k!='structure_reviews'}
    manifest['structure_property_review']['target_csv']=str(TARGET.relative_to(ROOT))
    dump(manifest_path,manifest)
    print(json.dumps({k:v for k,v in summary.items() if k!='structure_reviews'},ensure_ascii=False,indent=2))
    # Canonical channel refinement is the final label stage; do not restore the
    # superseded 108 source-statement pool when rerunning this earlier audit.
    from refine_optical_channels import main as refine_channels
    refine_channels()


if __name__=='__main__':
    main()
