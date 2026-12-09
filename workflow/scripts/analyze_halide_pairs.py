#!/usr/bin/env python3
"""卤素系列成对差值分析。

对每个 halide_substitution 系列，把成员的 assigned/reported 值（经
compound_id 或 structure_id 连接）按卤素排序，算相邻端点 Δ。三端系列
(Cl/Br/I) 单独标记。样本小的格子只做计数不下结论（沿用 halide_effect 口径）。

产出：
  05_deliverables/halide_pairs.csv
  05_deliverables/reports/HALIDE_SERIES.md
"""
import csv, os, statistics
from collections import defaultdict, Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL = os.path.join(ROOT, '03_curated', 'collected')
HALIDE_ORDER = {'F': 0, 'Cl': 1, 'Br': 2, 'I': 3}
PROPS = ['emission_nm', 'plqy_pct', 'lifetime', 'fwhm_nm']


def main():
    series = list(csv.DictReader(open(os.path.join(COL, 'series.csv'), newline='')))
    meas = list(csv.DictReader(open('03_curated/collected/measurements.csv', newline='')))
    struct = {r['structure_id']: r for r in csv.DictReader(
        open(os.path.join(COL, 'structures.csv'), newline=''))}

    by_member = defaultdict(list)  # (series_id,member key) -> value rows
    for r in meas:
        if r['value_status'] not in ('assigned', 'reported'):
            continue
        by_member[('cid', r['compound_id'])].append(r)
        if r['structure_id']:
            by_member[('sid', r['structure_id'])].append(r)

    members = defaultdict(list)
    for r in series:
        vals = by_member.get(('cid', r['compound_id']), []) + \
               by_member.get(('sid', r['structure_id']), [])
        members[r['series_id']].append((r, vals))

    pairs = []
    tri = defaultdict(set)  # series -> halides covered with values
    for sid, ms in members.items():
        ordered = []
        for r, vals in ms:
            hal = r['nominal_composition'].strip()
            if hal not in HALIDE_ORDER:
                continue
            for v in vals:
                if v['property'] in PROPS and v['value_si']:
                    ordered.append((hal, v, r))
        by_prop = defaultdict(list)
        for hal, v, r in ordered:
            by_prop[v['property']].append((hal, float(v['value_si']), v, r))
        for prop, items in by_prop.items():
            # 同卤素多值取中位
            by_hal = {}
            for hal, val, v, r in items:
                by_hal.setdefault(hal, []).append((val, v, r))
            uniq = sorted(by_hal.items(), key=lambda kv: HALIDE_ORDER[kv[0]])
            if len(uniq) < 2:
                continue
            for (h1, a), (h2, b) in zip(uniq, uniq[1:]):
                v1 = statistics.median(x[0] for x in a)
                v2 = statistics.median(x[0] for x in b)
                rep_a, rep_b = a[0][1], b[0][1]
                pairs.append(dict(
                    series_id=sid, property=prop, h_from=h1, h_to=h2,
                    value_from=round(v1, 4), value_to=round(v2, 4),
                    delta=round(v2 - v1, 4),
                    n_from=len(a), n_to=len(b),
                    sid_from=rep_a.get('structure_id', ''),
                    sid_to=rep_b.get('structure_id', ''),
                    formula_from=struct.get(rep_a.get('structure_id', ''), {}).get('formula', ''),
                    formula_to=struct.get(rep_b.get('structure_id', ''), {}).get('formula', ''),
                    same_excitation=str(rep_a.get('excitation_nm') == rep_b.get('excitation_nm') and bool(rep_a.get('excitation_nm'))),
                ))
            if len(uniq) == 3:
                tri[sid] = set(by_hal)

    # three-end series per A7 definition
    a7 = {r['series'] for r in csv.DictReader(
        open(os.path.join(ROOT, '04_models/audits/structure_property_review/A7_trihalide_coverage.csv'), newline=''))}

    out = os.path.join(ROOT, '05_deliverables', 'halide_pairs.csv')
    w = csv.DictWriter(open(out, 'w', newline=''),
                       fieldnames=['series_id', 'property', 'h_from', 'h_to',
                                   'value_from', 'value_to', 'delta',
                                   'n_from', 'n_to', 'sid_from', 'sid_to',
                                   'formula_from', 'formula_to', 'same_excitation'])
    w.writeheader()
    w.writerows(pairs)

    # report
    em = [p for p in pairs if p['property'] == 'emission_nm']
    rep = [f'# 卤素系列成对差值分析\n',
           f'系列成员有值对：**{len(pairs)}**（emission {len(em)}）'
           f'，覆盖系列 **{len(set(p["series_id"] for p in pairs))}** / 229\n']
    if em:
        cb = [p['delta'] for p in em if p['h_from'] == 'Cl' and p['h_to'] == 'Br']
        bi = [p['delta'] for p in em if p['h_from'] == 'Br' and p['h_to'] == 'I']
        ci = [p['delta'] for p in em if p['h_from'] == 'Cl' and p['h_to'] == 'I']
        rep.append('## 发射 Δ（同系列相邻卤素端点）\n')
        for lab, arr in [('Cl→Br', cb), ('Br→I', bi), ('Cl→I', ci)]:
            if arr:
                rep.append(f'- **{lab}**: n={len(arr)}, Δ 中位 '
                           f'{statistics.median(arr):+.1f} nm, 范围 '
                           f'[{min(arr):+.0f}, {max(arr):+.0f}]')
        rep.append('\n### 逐对明细\n')
        rep.append('| series | 对 | Δ nm | 成员式 | 同激发? |')
        rep.append('|---|---|---|---|---|')
        for p in sorted(em, key=lambda x: x['delta']):
            rep.append(f"| {p['series_id']} | {p['h_from']}→{p['h_to']} | "
                       f"{p['delta']:+.0f} ({p['value_from']:.0f}→{p['value_to']:.0f}) | "
                       f"{p['formula_from'][:24]}→{p['formula_to'][:24]} | {p['same_excitation']} |")
    rep.append('\n## 其他性质可用对数\n')
    for prop in PROPS[1:]:
        arr = [p for p in pairs if p['property'] == prop]
        rep.append(f'- {prop}: {len(arr)} 对')
        if arr:
            d = [p['delta'] for p in arr]
            rep.append(f'  - Δ 中位 {statistics.median(d):+.2f}, 范围 [{min(d):+.2f}, {max(d):+.2f}]')
    rep.append(f'\n> 三端全链系列（Cl/Br/I 均有值对）: {sorted(set(tri) & a7) if set(tri) & a7 else "无"}')
    rep.append('\n> 口径：同卤素多值取中位；same_excitation=两成员激发记录一致才记 True。'
               '条件不可比的对照仅供参考，不外推。')
    open(os.path.join(ROOT, '05_deliverables/reports/HALIDE_SERIES.md'), 'w').write('\n'.join(rep))
    print(f'pairs={len(pairs)} series_with_pairs={len(set(p["series_id"] for p in pairs))}')
    print('tri-end covered:', set(tri) & a7)


if __name__ == '__main__':
    main()
