"""Apply phase-2 structure-property review decisions outside the frozen 589-link scope.

Decisions live in 04_models/audits/structure_property_review/review_decisions_phase2.json
and cover link_status=provided measurement rows that the 20261101 frozen review did not
reach. Mirrors apply_review() in audit_structure_properties.py: verified_exact keeps the
structure link, every other status clears structure_id, and target eligibility requires a
verified value-bearing quotation in the local extracted text.
"""
import csv, hashlib, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COL = ROOT / '03_curated/collected'
AUDIT = ROOT / '04_models/audits/structure_property_review'
CORE = {'emission_nm', 'plqy_pct', 'lifetime', 'fwhm_nm'}
CONDITIONS = ['temperature_value', 'temperature_unit', 'excitation_nm', 'monitoring_nm',
              'sample_state', 'atmosphere', 'solvent', 'concentration', 'method',
              'emission_assignment', 'lifetime_component']
SOURCE_CACHE = {}


def norm(x):
    return re.sub(r'\s+', ' ', x or '')


def read_csv(path):
    rows = list(csv.DictReader(path.open(newline='', encoding='utf-8-sig')))
    return rows, list(rows[0]) if rows else []


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def source_info(file):
    if file in SOURCE_CACHE:
        return SOURCE_CACHE[file]
    pdf = ROOT / file
    txt = ROOT / '02_extracted/pdf_text' / (Path(file).stem + '.txt')
    text = txt.read_text(errors='replace') if txt.exists() else ''
    pages = text.split('\f')
    dois = re.findall(r'10\.\d{4,9}/[^\s<>"\]]+', text[:14000], re.I)
    dois = [d.rstrip('.,;:)†‡').lower() for d in dois if not d.endswith('/')]
    info = dict(pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest() if pdf.exists() else '',
                text_path=str(txt.relative_to(ROOT)), pages=pages, doi_candidates=list(dict.fromkeys(dois)))
    SOURCE_CACHE[file] = info
    return info


def locate_quote(row, override):
    info = source_info(row['source_file'])
    quote = override.get('evidence_quote', row.get('rt_evidence_quote', ''))
    needle = norm(quote)
    hits = [i + 1 for i, p in enumerate(info['pages']) if needle and needle in norm(p)]
    old_page = int(float(row.get('page') or 0))
    page = min(hits, key=lambda n: abs(n - old_page)) if hits else None
    context = ''
    if page:
        text = norm(info['pages'][page - 1])
        pos = text.find(needle)
        context = text[max(0, pos - 350):pos + len(needle) + 500]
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
        row.update(value_normalized=format(si * 1e9, '.12g'), unit_normalized='ns')
    else:
        si, si_unit = value, row['unit_raw']
        row.update(value_normalized=str(value), unit_normalized=row['unit_raw'])
    row.update(value_si=format(si, '.12g'), unit_si=si_unit)
    return si, si_unit, True


def apply_phase2(row, structures, override):
    old_sid = row['structure_id']
    status = override['link_status']
    if status not in {'verified_exact', 'rejected_identity', 'needs_structure_evidence',
                      'needs_phase_cif', 'multi_candidate', 'secondary_source', 'altered_sample'}:
        raise ValueError(f"Unknown phase-2 status {status} for {row['measurement_id']}")
    evidence = locate_quote(row, override)
    source = source_info(row['source_file'])
    row['sp_original_structure_id'] = old_sid
    row['sp_original_compound_id'] = row.get('compound_id', '')
    row['sp_original_conditions'] = json.dumps({k: row.get(k, '') for k in CONDITIONS}, ensure_ascii=False)
    row['sp_original_property'] = row['property']
    row['sp_original_unit_raw'] = row['unit_raw']
    notes = row.get('rt_notes', '')
    kind = 'reported_measurement'
    if re.search(r'DFT|TDDFT|计算带隙|非实验', notes, re.I):
        kind = 'calculated'
    if re.search(r'文献引用|引用文献值|综述转引|引文值|非本文新数据', notes):
        kind = 'secondary_report'
    row['sp_value_kind'] = override.get('value_kind', kind)
    row['sp_value_relation'] = override.get('value_relation', '=')
    sid = override.get('target_structure_id') or old_sid
    row['sp_candidate_structure_ids'] = sid
    row['sp_candidate_space_group'] = structures.get(sid, {}).get('space_group', '')
    row['sp_phase'] = override.get('phase', structures[sid]['space_group'] if status == 'verified_exact' and sid in structures else '')
    row['structure_id'] = sid if status == 'verified_exact' else ''
    if status == 'verified_exact' and sid != old_sid and sid in structures:
        row['compound_id'] = structures[sid]['compound_id']
        row['rt_compound_formula'] = structures[sid]['formula']
    for field in CONDITIONS + ['property', 'unit_raw', 'value_raw']:
        if field in override:
            row[field] = '' if override[field] is None else str(override[field])
    if 'temperature_K' in override:
        row['temperature_value'] = '' if override['temperature_K'] is None else str(override['temperature_K'])
        row['temperature_unit'] = 'K' if row['temperature_value'] else ''
    row['sp_review_status'] = status
    row['sp_review_note'] = override.get('note', '')
    row['sp_source_doi'] = structures[sid]['doi'].lower() if status == 'verified_exact' and sid in structures else (source['doi_candidates'][0] if source['doi_candidates'] else '')
    row['doi'] = row['sp_source_doi']
    row['sp_source_pdf_sha256'] = source['pdf_sha256']
    row['sp_source_text_path'] = source['text_path']
    row['sp_evidence_pages'] = ';'.join(map(str, evidence['evidence_pages']))
    row['sp_quote_verified'] = '1' if evidence['quote_verified'] else '0'
    row['sp_evidence_context'] = evidence['evidence_context']
    row['sp_evidence_quote'] = evidence['evidence_quote']
    if evidence['evidence_page']:
        row['page'] = str(evidence['evidence_page'])
    if row['property'] == 'lifetime':
        row['qc_flags'] = ('lifetime_component' if row.get('lifetime_component', '').startswith('tau') else 'lifetime_reported')
    row['structure_link_rule'] = 'evidence_review' if row['structure_id'] else 'review_no_exact_phase_link'
    row['structure_link_note'] = row['sp_review_note']
    row['reviewer'] = 'structure-property-review-phase2-20261102'
    row['sp_condition_status'] = 'partial_or_unspecified'
    row['sp_condition_evidence'] = override.get('condition_evidence', '')
    value, unit, valid = normalize_value(row)
    number = str(float(row['value_raw'])).rstrip('0').rstrip('.')
    value_visible = bool(re.search(r'(?<!\d)' + re.escape(number) + r'(?:\.0+)?(?!\d)', evidence['evidence_context'])) if number else False
    core = row['property'] in CORE
    kind = row['sp_value_kind']
    component = row.get('lifetime_component', '').startswith('tau')
    eligible = status == 'verified_exact' and core and kind == 'reported_measurement' and valid and evidence['quote_verified'] and value_visible and not component
    row['sp_target_eligible'] = '1' if eligible else '0'
    reasons = []
    if status != 'verified_exact':
        reasons.append(status)
    if not core:
        reasons.append('not_core_optical_target')
    if kind != 'reported_measurement':
        reasons.append(kind)
    if not evidence['quote_verified']:
        reasons.append('quote_not_found')
    if not value_visible:
        reasons.append('value_not_in_local_context')
    if component:
        reasons.append('decay_component_not_average')
    row['sp_target_exclusion'] = ';'.join(reasons)
    return row


def main():
    decisions = json.loads((AUDIT / 'review_decisions_phase2.json').read_text())
    overrides = decisions['measurements']
    rows, fields = read_csv(COL / 'measurements.csv')
    structures = {r['structure_id']: r for r in read_csv(COL / 'structures.csv')[0]}
    known = {r['measurement_id'] for r in rows}
    missing = set(overrides) - known
    if missing:
        raise SystemExit('Phase-2 decisions reference unknown measurements: ' + ','.join(sorted(missing)))
    applied = []
    for row in rows:
        ov = overrides.get(row['measurement_id'])
        if ov:
            applied.append(apply_phase2(row, structures, ov))
    write_csv(COL / 'measurements.csv', rows, fields)
    from collections import Counter
    stats = dict(applied=len(applied),
                 status=dict(Counter(r['sp_review_status'] for r in applied)),
                 eligible=sum(r['sp_target_eligible'] == '1' for r in applied),
                 verified_rows=sum(r['sp_review_status'] == 'verified_exact' for r in applied),
                 linked=sum(bool(r['structure_id']) for r in applied))
    (AUDIT / 'phase2_summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
