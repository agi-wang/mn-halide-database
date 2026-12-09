#!/usr/bin/env python3
"""apply_value_resolution.py — apply manual adjudication of the unresolved
measurement pools (ambiguous / multi_candidate / pending_page_check /
unresolvable) onto 03_curated/collected/measurements.csv.

Decisions live in 03_curated/collected/value_resolution_decisions.json so a
collect_task10.py rebuild can be repaired idempotently by re-running this
script (same pattern as apply_phase2_review.py).

Resolution semantics (writes value_status):
  assigned            -> value_status='assigned'; sets rt_paper_compound,
                         rt_compound_formula, rt_status, compound_id when the
                         signature is registered in compounds.csv; link_status
                         -> 'provided' (compound known, no structure linked)
  out_of_scope        -> value_status='out_of_scope'   (non-Mn-halide subject)
  secondary_citation  -> value_status='unresolvable'   (review/cited value,
                         not an own-paper measurement)
  family_level        -> value_status='unresolvable'   (generic family claim,
                         e.g. "Cs3MnX5 ~520 nm", no single owner)
  artifact            -> value_status='artifact'       (extraction artefact)
  unresolvable        -> value_status='unresolvable'

Every applied decision appends a provenance note to rt_notes and sets
reviewer='phase3-value-resolution'.  A decision may carry
"value_correction": {"value_raw": ..., "unit_raw": ...} when the paper text
contradicts the extracted number (evidence recorded in the note).
"""
import csv, json, os, sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
COLLECTED = os.path.join(ROOT, '03_curated', 'collected')
DECISIONS = os.path.join(COLLECTED, 'value_resolution_decisions.json')
MEAS = os.path.join(COLLECTED, 'measurements.csv')
COMPOUNDS = os.path.join(COLLECTED, 'compounds.csv')

RESOLUTION_TO_STATUS = {
    'assigned': 'assigned',
    'reported': 'reported',
    'reported_bound': 'reported_bound',
    'calculated': 'calculated',
    'out_of_scope': 'out_of_scope',
    'secondary_citation': 'unresolvable',
    'family_level': 'unresolvable',
    'artifact': 'artifact',
    'unresolvable': 'unresolvable',
}

# resolutions that rewrite the property label instead of value_status
# (e.g. excitation peaks mislabeled as emission_nm at extraction)
PROPERTY_FIX = 'property_fix'

POOL_STATUSES = {'ambiguous', 'multi_candidate', 'pending_page_check',
                 'unresolvable', 'pending_si'}


def load_decisions():
    with open(DECISIONS) as f:
        raw = json.load(f)
    if 'decisions' in raw:
        return raw, raw['decisions']
    return {'_meta': {}, 'decisions': raw}, {
        k: v for k, v in raw.items() if isinstance(v, dict)}


def main(dry_run=False):
    doc, decisions = load_decisions()
    registry = {r['compound_id'] for r in csv.DictReader(
        open(COMPOUNDS, newline=''))}

    rows = list(csv.DictReader(open(MEAS, newline='')))
    fields = list(rows[0])
    for extra in ('rt_status', 'rt_confidence', 'rt_paper_compound',
                  'rt_compound_formula', 'rt_evidence_quote', 'rt_notes',
                  'reviewer', 'link_status'):
        if extra not in fields:
            fields.append(extra)

    applied = skipped = coverage_added = 0
    stats = {}
    for r in rows:
        d = decisions.get(r['measurement_id'])
        if not d:
            continue
        res = d['resolution']
        if res == PROPERTY_FIX:
            already = r.get('reviewer') == 'phase3-value-resolution' and \
                r['property'] == d['property']
            if already and not d.get('reapply'):
                continue
            r['property'] = d['property']
            r['sp_target_eligible'] = '0'
            r['reviewer'] = 'phase3-value-resolution'
            note = f"[property_fix→{d['property']}] {d.get('note', '').strip()}".rstrip()
            prev = (r.get('rt_notes') or '').strip()
            r['rt_notes'] = (prev + ' | ' + note).strip(' |') if prev else note
            applied += 1
            stats[res] = stats.get(res, 0) + 1
            continue
        if res not in RESOLUTION_TO_STATUS:
            skipped += 1
            continue
        already = r.get('reviewer') == 'phase3-value-resolution' and \
            r['value_status'] == RESOLUTION_TO_STATUS[res]
        if already and not d.get('reapply'):
            continue

        gained_coverage = (r.get('rt_status') or '').strip() == ''
        r['value_status'] = RESOLUTION_TO_STATUS[res]
        r['reviewer'] = 'phase3-value-resolution'
        note = f"[{res}] {d.get('note', '').strip()}".rstrip()
        prev = (r.get('rt_notes') or '').strip()
        tag = f"[{res}]"
        if prev and tag not in prev:
            r['rt_notes'] = (prev + ' | ' + note).strip(' |')
        elif not prev:
            r['rt_notes'] = note
        if res == 'assigned':
            r['rt_status'] = 'assigned'
            if gained_coverage and not d.get('_covered_counted'):
                d['_covered_counted'] = True
                coverage_added += 1
            if d.get('compound_label'):
                r['rt_paper_compound'] = d['compound_label']
            if d.get('compound_formula'):
                r['rt_compound_formula'] = d['compound_formula']
            cid = d.get('compound_id', '')
            if cid and cid in registry:
                r['compound_id'] = cid
            elif cid:
                # decision names a registry id that does not exist -> flag
                r['rt_notes'] += f' [WARN: compound_id {cid} not in registry]'
            if d.get('structure_id'):
                r['structure_id'] = d['structure_id']
                r['link_status'] = 'assigned'
            elif r.get('link_status') in ('unmatched_empty',
                                          'unmatched_unparsed', ''):
                r['link_status'] = 'provided'
            r['rt_confidence'] = d.get('confidence', 'high')
        if d.get('clear_compound'):
            r['compound_id'] = ''
            r['structure_id'] = ''
        vc = d.get('value_correction')
        if vc:
            r['value_raw'] = str(vc.get('value_raw', r['value_raw']))
            if vc.get('unit_raw'):
                r['unit_raw'] = vc['unit_raw']
        applied += 1
        stats[res] = stats.get(res, 0) + 1

    if not dry_run:
        with open(MEAS, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        # persist coverage bookkeeping: rows that gained a non-empty
        # rt_status via this mechanism (baseline 224 backfilled from the
        # first two application runs; future runs increment here)
        meta = doc.setdefault('_meta', {})
        prev = meta.get('coverage_added', 224)
        meta['coverage_added'] = prev + coverage_added
        doc['decisions'] = decisions
        with open(DECISIONS, 'w') as f:
            json.dump(doc, f, indent=1, sort_keys=True)

    print(f'applied {applied} | skipped {skipped} | by resolution: {stats}')
    if dry_run:
        print('(dry-run: file untouched)')


if __name__ == '__main__':
    main(dry_run='--dry-run' in sys.argv)
