"""结构-数值链接复核循环状态器。

每轮跑一遍：
    python3 scripts/loop_status.py            # 打印水位 + 剩余未判对（附线索）
    python3 scripts/loop_status.py --csv      # 剩余对写 phase2_triage.csv
    python3 scripts/loop_status.py --sync     # 从当前表刷新采集 manifest

状态读自 collected/measurements.csv（sp_review_status 列）与
paper_db/papers.sqlite（formula_mentions 判别线索）。
"""
import csv
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

from idem import atomic_write_text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLLECTED = os.path.join(ROOT, '03_curated', 'collected')
AUDIT_DIR = os.path.join(ROOT, '04_models', 'audits', 'structure_property_review')
PAPER_DB = os.path.join(ROOT, '03_curated', 'paper_db', 'papers.sqlite')
VALID = {'assigned', 'reported'}


def stem(source_file):
    return os.path.splitext(os.path.basename(source_file))[0]


def sync_manifest():
    """Refresh derived counts without rebuilding or changing reviewed data."""
    collected = Path(COLLECTED)
    def read(name):
        with (collected / (name + '.csv')).open(newline='', encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))
    measurements = read('measurements')
    statuses = Counter(r['value_status'] for r in measurements)
    valid = [r for r in measurements if r['value_status'] in VALID and r['compound_id']]
    linked = [r for r in valid if r['structure_id']]
    canonical = read('reviewed_structure_properties_expanded')
    manifest_path = collected / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest.update(n_structures=len(read('structures')), n_compounds=len(read('compounds')),
                    n_values=len(measurements), n_assigned=statuses['assigned'],
                    n_reported=statuses['reported'], n_pending=len(read('pending_unassigned')),
                    n_series=len(read('series')), n_conditions=len(read('conditions')))
    manifest.pop('n_high', None)  # Old extraction confidence is not a current review status.
    manifest['readthrough_merge'].update(
        covered=sum(bool(r['rt_status']) for r in measurements),
        status_counts=dict(statuses), pending_rows=manifest['n_pending'],
        with_compound_id=sum(bool(r['compound_id']) for r in measurements),
        decision_scope='decisions/packages describe the initial readthrough batch; covered/status_counts reflect current tables including later adjudications.')
    manifest['structure_property_review']['scope'] = 'Historical first-stage review; current totals are in current_progress.'
    manifest['current_progress'] = dict(
        valid_with_compound=len(valid), linked=len(linked),
        verified_exact=sum(r['sp_review_status'] == 'verified_exact' for r in linked),
        unreviewed=sum(not r['sp_review_status'] for r in linked),
        target_eligible=sum(r['sp_target_eligible'] == '1' for r in linked),
        canonical_observations=len(canonical),
        canonical_structures=len({r['structure_id'] for r in canonical}),
        canonical_property_counts=dict(Counter(r['property'] for r in canonical)),
        canonical_path='03_curated/collected/reviewed_structure_properties_expanded.csv',
        model_path='04_models/canonical_baseline',
        counting_policy='n_assigned/n_reported count value_status; valid_with_compound also requires compound_id; rt_status is retained provenance, not the final adjudication status.',
        geometry_scope='geos retains the initial extraction snapshot; current structure geometry is in structures.csv.')
    atomic_write_text(str(manifest_path), json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest


def main():
    if '--sync' in sys.argv:
        sync_manifest()
        print('已从当前采集表刷新 manifest.json')
    measurements = list(csv.DictReader(open(os.path.join(COLLECTED, 'measurements.csv'), newline='')))
    structures = {r['structure_id']: r for r in csv.DictReader(open(os.path.join(COLLECTED, 'structures.csv'), newline=''))}
    valid = [r for r in measurements if r['value_status'] in VALID and r['compound_id']]
    linked = [r for r in valid if r['structure_id']]
    rejected = sum(1 for r in valid if not r['structure_id'] and r['sp_review_status'] == 'rejected_identity')
    status = Counter(r['sp_review_status'] for r in linked)
    eligible = sum(1 for r in linked if r['sp_target_eligible'] == '1')
    un = [r for r in linked if r['sp_review_status'] == '']

    con = sqlite3.connect(PAPER_DB)
    paper = {row[0]: row[1:] for row in con.execute(
        'SELECT stem, title, formula_mentions, doi FROM papers')}
    con.close()

    pairs = defaultdict(list)
    for r in un:
        pairs[(r['structure_id'], stem(r['source_file']))].append(r)

    print('== 水位 ==')
    print(f'valid {len(valid)} | linked {len(linked)} | verified {status["verified_exact"]} '
          f'| rejected {rejected} | eligible {eligible} | unreviewed {len(un)} '
          f'({len(pairs)} pairs / {len(set(p[0] for p in pairs))} structures)')
    print()
    print('== 剩余未判对（按行数排序，附论文主体式线索）==')
    rows_out = []
    for (sid, st), rows in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
        srow = structures.get(sid, {})
        fm = paper.get(st, ('', '', ''))[1] if st in paper else ''
        title = paper.get(st, ('', '', ''))[0][:60] if st in paper else ''
        print(f"{sid:>8} {st[:52]:52} {len(rows):3}r")
        print(f"         CIF: {srow.get('formula','?'):28} | 论文式: {(fm or 'n/a')[:90]}")
        rows_out.append({
            'structure_id': sid, 'stem': st, 'n_rows': len(rows),
            'cif_formula': srow.get('formula', ''), 'cif_space_group': srow.get('space_group', ''),
            'cif_doi': srow.get('doi', ''), 'paper_formula_mentions': fm,
            'paper_title': title, 'properties': ';'.join(sorted({r['property'] for r in rows})),
        })
    if '--csv' in sys.argv:
        out = os.path.join(AUDIT_DIR, 'phase2_triage.csv')
        fields = ['structure_id', 'stem', 'n_rows', 'cif_formula', 'cif_space_group',
                  'cif_doi', 'paper_formula_mentions', 'paper_title', 'properties']
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)
        print(f'\nwritten -> {out} ({len(rows_out)} pairs)')


if __name__ == '__main__':
    main()
