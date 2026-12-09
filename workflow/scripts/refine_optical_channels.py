#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply source-reviewed observation merges and emission-channel assignments.

Source statements remain in measurements.csv; independent observations have one
canonical row. Missing conditions are never borrowed from another observation.
"""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import zipfile

from idem import atomic_write_text, sha256_file
from audit_structure_properties import CONDITIONS, read_csv, write_csv, dump

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'04_models/audits/channel_refinement'
COL=ROOT/'03_curated/collected'
TARGET=COL/'reviewed_structure_properties.csv'
SNAPSHOT=OUT/'previous_inputs.zip'


def snapshot_bytes(path, expected=None):
    with zipfile.ZipFile(SNAPSHOT) as z:blob=z.read(str(path))
    if expected and hashlib.sha256(blob).hexdigest()!=expected:raise ValueError('Snapshot digest mismatch: '+str(path))
    return blob


def historical_input_valid(path,digest):
    current=ROOT/path
    if current.is_file() and sha256_file(current)==digest:return True
    try:return hashlib.sha256(snapshot_bytes(path)).hexdigest()==digest
    except KeyError:return False


def main():
    snapshot_manifest=json.loads((OUT/'previous_inputs_manifest.json').read_text())
    if sha256_file(SNAPSHOT)!=snapshot_manifest['archive_sha256']:raise ValueError('Frozen input archive checksum mismatch')
    decisions=json.loads((OUT/'decisions.json').read_text())
    frozen=list(csv.DictReader(io.StringIO(snapshot_bytes('03_curated/collected/reviewed_structure_properties.csv').decode())))
    original={r['measurement_id']:r for r in frozen}
    if set(original)!=set(decisions['assignments']):raise ValueError('Every frozen source observation needs a channel decision')
    by_id={k:r.copy() for k,r in original.items()}
    merge_to={member:g['canonical_id'] for g in decisions['merges'] for member in g['members']}
    merge_reason={member:g['reason'] for g in decisions['merges'] for member in g['members']}
    for group in decisions['merges']:
        rr=[original[mid] for mid in group['members']]
        if any(len({r[k] for r in rr})!=1 for k in ['structure_id','sp_source_doi','property','value_si','unit_si','sp_phase']):
            raise ValueError('Cannot merge different materials/properties/values/phases')
        # Conflicting explicit conditions are never merged, even at equal target values.
        for k in CONDITIONS:
            values={r.get(k,'') for r in rr if r.get(k,'')}
            if len(values)>1:raise ValueError('Conflicting condition in merge: '+k)
    for mid,row in by_id.items():
        d=decisions['assignments'][mid];channel=d['emission_channel']
        if channel not in {'mn','ligand','ste','mixed','unresolved'}:raise ValueError('Unknown channel')
        for e in d['evidence']:
            pages=(ROOT/e['text_path']).read_text().split('\f')
            if ' '.join(e['quote'].split()) not in ' '.join(pages[e['page']-1].split()):
                raise ValueError('Channel evidence not found: '+mid)
        canonical=merge_to.get(mid,mid)
        row.update(emission_channel=channel,channel_assignment_status=d['status'],
            channel_evidence_json=json.dumps(d['evidence'],ensure_ascii=False),channel_review_note=d['note'],
            lifetime_regime=d.get('lifetime_regime','not_applicable'),condition_scope=d.get('condition_scope','single_observation_partial_conditions'),
            sp_canonical_observation_id=canonical,dedup_role='primary' if canonical==mid else 'repeat',
            sp_duplicate_of='' if canonical==mid else canonical,observation_merge_reason=merge_reason.get(mid,''))
        if mid in decisions['condition_only']:
            row.update(property='monitoring_nm',sp_value_kind='measurement_condition',sp_target_eligible='0',
                sp_target_exclusion='monitoring_setting_not_independent_emission_measurement',value_status='condition_only')
            # The 580 nm is preserved as a condition, not converted to a second peak.
            row['monitoring_nm']=row['value_raw']
    groups={}
    for mid,r in by_id.items():groups.setdefault(r['sp_canonical_observation_id'],[]).append(mid)
    canonical=[]
    for mid,r in by_id.items():
        members=groups[r['sp_canonical_observation_id']]
        r['source_measurement_ids_json']=json.dumps(sorted(members))
        r['n_source_statements']=str(len(members))
        r['observation_version']='channel_refined_20261102'
        if r['dedup_role']=='primary' and r['sp_target_eligible']=='1':
            r['source_evidence_json']=json.dumps([dict(measurement_id=m,source_file=original[m]['source_file'],
                source_doi=original[m]['sp_source_doi'],pdf_page=original[m]['page'],quote=original[m]['sp_evidence_quote'] or original[m]['sp_evidence_context'],
                original_conditions={k:original[m].get(k,'') for k in CONDITIONS}) for m in sorted(members)],ensure_ascii=False)
            canonical.append(r)
    master,fields=read_csv(COL/'measurements.csv')
    for row in master:
        if row['measurement_id'] in by_id:row.update(by_id[row['measurement_id']])
    write_csv(COL/'measurements.csv',master,list(dict.fromkeys(fields+[k for r in by_id.values() for k in r])))
    write_csv(TARGET,canonical)
    write_csv(OUT/'source_statement_crosswalk.csv',[dict(source_measurement_id=mid,
        canonical_observation_id=r['sp_canonical_observation_id'],dedup_role=r['dedup_role'],
        emission_channel=r['emission_channel'],property=r['property'],source_property=original[mid]['property'],
        value_si=r['value_si'],source_value_si=original[mid]['value_si'],source_file=r['source_file'],pdf_page=r['page'],
        merge_reason=r['observation_merge_reason'],target_eligible=r['sp_target_eligible']) for mid,r in by_id.items()])
    review=ROOT/'04_models/audits/structure_property_review'
    links,fields=read_csv(review/'reviewed_links.csv')
    for row in links:
        if row['measurement_id'] in by_id:row.update(by_id[row['measurement_id']])
    write_csv(review/'reviewed_links.csv',links,list(dict.fromkeys(fields+[k for r in links for k in r])))
    summary=json.loads((review/'summary.json').read_text())
    summary.update(target_rows=len(canonical),target_structures=len({r['structure_id'] for r in canonical}),
        property_corrections=sum(r['property']!=r['sp_original_property'] for r in links),
        target_property_counts=dict(Counter(r['property'] for r in canonical)),
        target_rows_with_numeric_temperature=sum(bool(r.get('temperature_value')) for r in canonical),
        target_rows_with_excitation=sum(bool(r.get('excitation_nm')) for r in canonical),
        channel_refinement=dict(source_statements=len(frozen),merged_statements=len(frozen)-len(groups),
            condition_only=len(decisions['condition_only']),channel_counts=dict(Counter(r['emission_channel'] for r in canonical))),
        policy='Canonical observations with reviewed channels; original statements and merged provenance retained; no condition imputation or averaging.')
    for s in summary.get('structure_reviews',[]):s['eligible_target_rows']=sum(r['structure_id']==s['structure_id'] for r in canonical)
    dump(review/'summary.json',summary)
    structure_rows,structure_fields=read_csv(review/'structure_review.csv')
    for r in structure_rows:r['eligible_target_rows']=sum(o['structure_id']==r['structure_id'] for o in canonical)
    write_csv(review/'structure_review.csv',structure_rows,structure_fields)
    manifest=json.loads((COL/'manifest.json').read_text());manifest['structure_property_review']={k:v for k,v in summary.items() if k!='structure_reviews'};dump(COL/'manifest.json',manifest)
    checks=dict(source_108_ids_preserved=len(by_id)==108,all_master_ids_unique=len(master)==len({r['measurement_id'] for r in master}),
        canonical_ids_unique=len(canonical)==len({r['measurement_id'] for r in canonical}),
        values_never_averaged_or_modified=all(r['value_si']==original[r['measurement_id']]['value_si'] for r in canonical),
        conditions_equal_canonical_primary_source=all(all(r.get(k,'')==original[r['measurement_id']].get(k,'') for k in CONDITIONS) for r in canonical),
        every_source_statement_accounted_for=sum(len(json.loads(r['source_measurement_ids_json'])) for r in canonical)+len(decisions['condition_only'])==len(frozen),
        distinct_295_310K_observations_retained=all(mid in {r['measurement_id'] for r in canonical} for mid in ['M011971','M011972']))
    report=dict(all_passed=all(checks.values()),checks=checks,source_statements=len(frozen),canonical_observations=len(canonical),
        merged_duplicate_statements=len(frozen)-len(groups),condition_only=len(decisions['condition_only']),
        channel_counts=dict(Counter(r['emission_channel'] for r in canonical)),property_counts=dict(Counter(r['property'] for r in canonical)),
        merges=decisions['merges'],numeric_temperature=summary['target_rows_with_numeric_temperature'],excitation=summary['target_rows_with_excitation'])
    dump(OUT/'summary.json',report)
    inputs=[OUT/'decisions.json',OUT/'previous_inputs_manifest.json',SNAPSHOT,Path(__file__)]+[ROOT/e['text_path'] for d in decisions['assignments'].values() for e in d['evidence']]
    dump(OUT/'manifest.json',dict(input_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in inputs},
        output_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in [TARGET,OUT/'source_statement_crosswalk.csv',OUT/'summary.json']}))
    if not report['all_passed']:raise ValueError('Observation refinement audit failed')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
