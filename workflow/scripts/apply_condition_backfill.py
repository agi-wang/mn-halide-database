"""Apply ctx-evidence condition backfills to measurements.csv (idempotent).

Only empty fields are written; evidence strings land in cond_evidence and a
'cond_backfill' qc flag marks provenance. Existing values are never overwritten.
"""
import csv, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEAS = os.path.join(ROOT, '03_curated', 'collected', 'measurements.csv')
AUD = os.path.join(ROOT, '04_models', 'audits', 'structure_property_review',
                   'B_condition_backfill.json')


def main():
    dec = json.load(open(AUD))['measurements']
    rows = list(csv.DictReader(open(MEAS, newline='', encoding='utf-8-sig')))
    fields = list(rows[0])
    for extra in ('cond_evidence',):
        if extra not in fields:
            fields.append(extra)
    n = 0
    for r in rows:
        d = dec.get(r['measurement_id'])
        if not d:
            continue
        wrote = []
        if 'temperature' in d and not (r.get('temperature_value') or '').strip():
            v, u, ev = d['temperature']
            r['temperature_value'], r['temperature_unit'] = v, u
            wrote.append(f'temp={v}{u}')
        if 'excitation_nm' in d and not (r.get('excitation_nm') or '').strip():
            v, ev = d['excitation_nm']
            r['excitation_nm'] = v
            wrote.append(f'exc={v}')
        if 'monitoring_nm' in d and not (r.get('monitoring_nm') or '').strip():
            v, ev = d['monitoring_nm']
            r['monitoring_nm'] = v
            wrote.append(f'mon={v}')
        if 'sample_state' in d and not (r.get('sample_state') or '').strip():
            v, ev = d['sample_state']
            r['sample_state'] = v
            wrote.append(f'state={v}')
        if wrote:
            evs = '; '.join(ev for tup in d.values() for ev in [tup[-1]])
            r['cond_evidence'] = ((r.get('cond_evidence') or '') + ' | ' +
                                  'backfill[' + ', '.join(wrote) + '] ' + evs).strip(' |')
            qc = r.get('qc_flags') or ''
            if 'cond_backfill' not in qc:
                r['qc_flags'] = (qc + ';cond_backfill').strip(';')
            n += 1
    with open(MEAS, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'backfilled conditions on {n} rows')


if __name__ == '__main__':
    main()
