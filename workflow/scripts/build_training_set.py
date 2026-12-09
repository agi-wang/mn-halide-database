#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build v3 from reviewed, condition-specific observations. Never average labels.

Run audit_structure_properties.py first. Each row is one cited measurement,
not one Mn site or a median across phases, temperatures, papers or sample forms.
"""
import csv
import io
from collections import Counter
from pathlib import Path

from idem import atomic_write_text

ROOT = Path(__file__).resolve().parents[1]
COL = ROOT / '03_curated/collected'
TARGETS = COL / 'reviewed_structure_properties.csv'
OUT = ROOT / '05_deliverables/TRAINING_SET_v3.csv'
REPORT = ROOT / '05_deliverables/reports/TRAINING_SET_v3_REPORT.md'


def load(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def main():
    if not TARGETS.exists():
        raise SystemExit('先运行 python3 scripts/audit_structure_properties.py。')
    measurements = load(TARGETS)
    structures = {r['structure_id']: r for r in load(COL / 'structures.csv')}
    rows = []
    for r in measurements:
        if r.get('sp_target_eligible') != '1' or r.get('dedup_role') == 'repeat':
            continue
        s = structures[r['structure_id']]
        prop, value = r['property'], float(r['value_si'])
        row = {k: s.get(k, '') for k in ['structure_id','compound_id','formula','space_group','phase',
            'mn_cn_set','mn_geometry_set','geom_status','n_mn_sites','mn_cn_max','n_halide_bonds','mean_mn_x_A']}
        row.update(training_row_id=r['measurement_id'],measurement_id=r['measurement_id'],
            target_property=prop,target_value=r['value_si'],target_unit=r['unit_si'],
            tier='B' if prop=='emission_nm' else 'C' if prop=='plqy_pct' else 'single_property',
            emission_nm=r['value_si'] if prop=='emission_nm' else '',n_emission=1 if prop=='emission_nm' else 0,
            plqy=r['value_si'] if prop=='plqy_pct' else '',plqy_pct=format(value*100,'.12g') if prop=='plqy_pct' else '',n_plqy=1 if prop=='plqy_pct' else 0,
            lifetime_ns=format(value*1e9,'.12g') if prop=='lifetime' else '',n_lifetime=1 if prop=='lifetime' else 0,
            lifetime_regime=r.get('lifetime_regime','') if prop=='lifetime' else '',fwhm_nm=r['value_si'] if prop=='fwhm_nm' else '',
            emission_channel=r.get('emission_channel','unresolved'),channel_assignment_status=r.get('channel_assignment_status',''),
            source_measurement_ids_json=r.get('source_measurement_ids_json',''),source_evidence_json=r.get('source_evidence_json',''),
            condition_scope=r.get('condition_scope',''),
            mn_direct_halide=s.get('mn_direct_halide') or s.get('mn_direct_halide_v2',''),halide_family=s.get('halide_nominal',''),
            label_confidence='evidence_reviewed',cond_id=r['cond_id'],
            sample_state=r.get('sample_state',''),temperature_K=r.get('temperature_value',''),temperature_text=r.get('temperature_text',''),
            excitation_nm=r.get('excitation_nm',''),monitoring_nm=r.get('monitoring_nm',''),atmosphere=r.get('atmosphere',''),
            solvent=r.get('solvent',''),emission_assignment=r.get('emission_assignment',''),lifetime_component=r.get('lifetime_component',''),
            cond_confidence=r.get('cond_confidence',''),pair_strict='0',pair_n='',
            source_doi=r['sp_source_doi'],source_file=r['source_file'],source_page=r['page'],
            source_locator=r.get('page_table_figure',''),evidence_quote=r.get('sp_evidence_quote') or r.get('rt_evidence_quote',''),
            phase_review=r['sp_phase'],review_note=r['sp_review_note'],
            split_group=s.get('doi') or r['sp_source_doi'])
        row['cond_completeness']=sum(bool(row[k]) for k in ['sample_state','temperature_K','excitation_nm','atmosphere'])
        rows.append(row)
    rows.sort(key=lambda r:(r['structure_id'],r['cond_id'],r['target_property'],r['measurement_id']))
    fields=list(dict.fromkeys(k for r in rows for k in r))
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    atomic_write_text(str(OUT),buf.getvalue())
    props=Counter(r['target_property'] for r in rows)
    report=['# 训练集 v3 · 逐观察、逐条件的审核版本','',
        '数据源：`03_curated/collected/reviewed_structure_properties.csv`。由 `scripts/build_training_set.py` 生成。','',
        f'共 {len(rows)} 条去除同条件同值重复后的观察，覆盖 {len({r["structure_id"] for r in rows})} 个结构。',
        '每行保留测量 ID、晶型、样品态、温度/激发/监测条件、来源 DOI/PDF/页码与原文。','',
        '| 属性 | 行数 |','|---|---:|']+[f'| {p} | {n} |' for p,n in sorted(props.items())]+['',
        '旧实现按结构取中位数，会混合晶型、温度、激发及样品态；该路径已移除。',
        '没有把发射与 PLQY 仅凭同页或未知条件合成严格配对。未核实的条件保持空值，室温文字不换算成精确 298.15 K。',
        '这些是可追溯的监督候选；执行特定任务前仍须限制测量条件、发射通道与结构质量。',
        '按论文、化学家族及结构组进行验证划分；同一材料的多条件记录不得随机拆到两边。',
        '当前按通道分组基线由 scripts/train_channel_baselines.py 生成，结果见 HTML 报告 04f；04b/04d/04e保留旧范围实验及输入快照，不代表当前通道定义。','']
    atomic_write_text(str(REPORT),'\n'.join(report))
    print(f'{len(rows)} observations / {len({r["structure_id"] for r in rows})} structures -> {OUT}')


if __name__ == '__main__':
    main()
