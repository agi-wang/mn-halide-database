#!/usr/bin/env python3
"""Maintain the Mn photophysics mechanism, source context and calculation gates.

Does not run quantum jobs, impute experimental conditions or overwrite old results.
"""
import argparse
import csv
import json
from datetime import datetime,timezone
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np

from idem import atomic_write_text, sha256_file
from report_research_matrix import checked

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'04_models/photophysics'
SEVEN=ROOT/'04_models/seven_crystal_physics'
MATRIX=ROOT/'03_features/research_matrix'


def dump(path,value):
    atomic_write_text(str(path),json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def check_conditions(record,absorption=False):
    protocol=json.loads((OUT/'protocol.json').read_text())['mechanism']
    for key in protocol['conditions_required']:
        if absorption and key=='excitation_nm':continue
        if record.get(key) in (None,''):raise ValueError('Missing condition: '+key)
    for key in ['temperature_K','excitation_nm']:
        if absorption and key=='excitation_nm':continue
        value=record[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value<=0:
            raise ValueError('Invalid condition: '+key)


def kinetic_observables(record):
    """Mn emission from a three-state, transient first-order population model."""
    check_conditions(record)
    protocol=json.loads((OUT/'protocol.json').read_text())['mechanism']
    fraction=record.get('direct_mn_absorption_fraction')
    if not isinstance(fraction,dict) or not fraction.get('evidence_ref'):
        raise ValueError('Absorption branching requires a value and evidence_ref')
    direct=fraction.get('value')
    if isinstance(direct,bool) or not isinstance(direct,(float,int)) or not np.isfinite(direct) or not 0<=direct<=1:
        raise ValueError('Absorbed-photon branching must be in [0,1]')
    relaxation=record.get('direct_mn_relaxation_yield')
    if not isinstance(relaxation,dict) or not relaxation.get('evidence_ref'):
        raise ValueError('Direct Mn relaxation yield requires provenance')
    eta=relaxation.get('value')
    if isinstance(eta,bool) or not isinstance(eta,(float,int)) or not np.isfinite(eta) or not 0<=eta<=1:
        raise ValueError('Direct Mn relaxation yield must be in [0,1]')
    rates={};provenance={}
    for key in protocol['rate_parameters']:
        row=record.get('rates',{}).get(key)
        if not isinstance(row,dict) or not row.get('evidence_ref') or row.get('unit')!='s^-1':
            raise ValueError('Rate requires provenance and s^-1 unit: '+key)
        value=row.get('value')
        if isinstance(value,bool) or not isinstance(value,(float,int)) or not np.isfinite(value) or value<0:
            raise ValueError('Missing or invalid rate: '+key)
        if value==0 and not row.get('zero_reason'):
            raise ValueError('Zero rate requires an explicit zero_reason: '+key)
        rates[key]=float(value);provenance[key]=row
    ks=rates['k_isc']+rates['k_s_loss'];kt=rates['k_transfer']+rates['k_t_loss']
    km=rates['k_r']+rates['k_nr']+rates['k_back_transfer']
    # Columns are source states; lost population leaves this transient system.
    generator=np.array([[-ks,0,0],[rates['k_isc'],-kt,rates['k_back_transfer']],
                        [0,rates['k_transfer'],-km]],dtype=float)
    eigenvalues=np.linalg.eigvals(generator)
    if np.max(eigenvalues.real)>=0 or np.linalg.cond(generator)>1e12:
        raise ValueError('Population model has a nondecaying or numerically unresolved channel')
    initial=np.array([1-direct,0,direct*eta],dtype=float)
    integral=np.linalg.solve(-generator,initial)
    first_moment=np.linalg.solve(-generator,integral)
    phi=float(rates['k_r']*integral[2])
    early_loss=direct*(1-eta)
    loss=float(early_loss+rates['k_s_loss']*integral[0]+rates['k_t_loss']*integral[1]+rates['k_nr']*integral[2])
    if np.min(integral)<-1e-12 or not -1e-10<=phi<=1+1e-10 or not np.isclose(phi+loss,1,atol=1e-9,rtol=0):
        raise ValueError('Population / photon conservation failed')
    return dict(status='conditional_model_result',model_version='mn-photophysics-v1',
                structure_id=record['structure_id'],temperature_K=record['temperature_K'],
                excitation_nm=record['excitation_nm'],sample_state=record['sample_state'],
                plqy_fraction=phi,mean_emission_time_s=float(first_moment[2]/integral[2]) if phi>0 else None,
                non_mn_emission_or_loss_probability=loss,population_decay_rates_s_inverse=(-eigenvalues.real).tolist(),
                initial_population=initial.tolist(),rate_provenance=provenance,
                branching_provenance=fraction,direct_relaxation_provenance=relaxation,early_loss_probability=early_loss,
                note='Conditional on supplied first-order rates. Mean emission time is not a monoexponential fitted lifetime. No emission wavelength is inferred from rates or KS gaps.')


def spectrum_observables(record):
    """Read peaks from a provenance-bearing wavelength-domain optical spectrum."""
    kind=record.get('spectrum_kind')
    check_conditions(record,absorption=kind=='absorption')
    for key in ['evidence_ref','method','emitting_state' if kind=='emission' else 'initial_state']:
        if not record.get(key):raise ValueError('Missing spectrum provenance: '+key)
    conventions={'emission':['photon_flux_per_nm','radiant_power_per_nm'],
                 'absorption':['molar_absorptivity_L_mol_cm','absorption_coefficient_cm_inverse']}
    if kind not in conventions or record.get('intensity_kind') not in conventions[kind]:
        raise ValueError('Require an explicit absorption or emission intensity convention')
    wavelength=np.asarray(record.get('wavelength_nm',[]),dtype=float)
    intensity=np.asarray(record.get('intensity',[]),dtype=float)
    if (wavelength.ndim!=1 or wavelength.size<3 or wavelength.shape!=intensity.shape or
            not np.isfinite(wavelength).all() or not np.isfinite(intensity).all() or
            np.any(wavelength<=0) or np.any(np.diff(wavelength)<=0) or np.any(intensity<0) or intensity.max()<=0):
        raise ValueError('Require finite, positive, increasing wavelength samples and nonnegative nonzero intensities')
    peaks=np.flatnonzero(intensity==intensity.max())
    if 0 in peaks or len(wavelength)-1 in peaks:
        raise ValueError('Peak reaches a spectral boundary; extend the calculated range')
    local=np.flatnonzero((intensity[1:-1]>intensity[:-2]) & (intensity[1:-1]>=intensity[2:]))+1
    return dict(status='conditional_model_result',spectrum_kind=kind,structure_id=record['structure_id'],
                temperature_K=record['temperature_K'],excitation_nm=record.get('excitation_nm'),sample_state=record['sample_state'],
                peak_wavelengths_nm=wavelength[peaks].tolist(),intensity_kind=record['intensity_kind'],
                sampled_local_maxima_nm=wavelength[local].tolist(),
                maximum_grid_spacing_nm=float(np.diff(wavelength).max()),evidence_ref=record['evidence_ref'],
                method=record['method'],state=record.get('emitting_state') or record.get('initial_state'),
                note='Sampled maxima, not a validation claim or automatic assignment of noisy local extrema. Emission spectral densities need a Jacobian when changing energy/wavelength axes; absorption coefficients are pointwise response functions. No KS-gap conversion.')


def prepare():
    for folder in [SEVEN,ROOT/'04_models/green_pair_physics',MATRIX]:checked(folder)
    protocol=json.loads((OUT/'protocol.json').read_text())
    facts=list(csv.DictReader((MATRIX/'facts_long.csv').open()))
    inputs=json.loads((SEVEN/'inputs.json').read_text())
    models=json.loads((ROOT/'04_models/green_pair_physics/optimized_models.json').read_text())
    sources={str(OUT.relative_to(ROOT)/'protocol.json'):sha256_file(OUT/'protocol.json'),
             str(MATRIX.relative_to(ROOT)/'facts_long.csv'):sha256_file(MATRIX/'facts_long.csv')}
    benchmark=protocol['benchmark']
    if sha256_file(ROOT/benchmark['source_file'])!=benchmark['source_file_sha256']:
        raise ValueError('Benchmark source changed')
    sources[benchmark['source_file']]=benchmark['source_file_sha256']
    previous=OUT/protocol['calculation']['previous_attempt']
    sources[str(previous.relative_to(ROOT))]=sha256_file(previous)
    ledger=OUT/'primary_evidence.json'
    sources[str(ledger.relative_to(ROOT))]=sha256_file(ledger)
    seen={r['fact_id'] for r in facts}
    for row in json.loads(ledger.read_text())['facts']:
        if row['fact_id'] in seen:raise ValueError('Duplicate primary observation: '+row['fact_id'])
        pages=(ROOT/row['source_text_path']).read_text().split('\f')
        for e in [dict(pdf_page=row['pdf_page'],quote=row['evidence'])]+row['condition_evidence']:
            if ' '.join(e['quote'].split()) not in ' '.join(pages[e['pdf_page']-1].split()):
                raise ValueError('Primary quote missing: '+row['fact_id'])
        for name in ['source_file','source_text_path']:
            sources[row[name]]=sha256_file(ROOT/row[name])
        facts.append(row);seen.add(row['fact_id'])
    records=[]
    for entry in inputs:
        sid=entry['structure_id'];directory=SEVEN/sid
        if sha256_file(ROOT/entry['cif_path'])!=entry['cif_sha256']:
            raise ValueError('CIF source changed: '+sid)
        if sha256_file(directory/'crystal_molecule.xyz')!=entry['xyz_sha256']:
            raise ValueError('Crystal molecule source changed: '+sid)
        observations=[r for r in facts if r['structure_id']==sid and r['value_kind']=='reported_measurement'
                      and r['property'] in ['absorption_nm','emission_nm','plqy_pct','lifetime','fwhm_wavenumber_cm-1']]
        for row in observations:
            path=ROOT/row['source_file'];sources[row['source_file']]=sha256_file(path)
        xtb=json.loads((directory/'xtb.json').read_text());dft=json.loads((directory/'dft.json').read_text())
        record=dict(calculation_id=sid,kind='literature_parent',source_cif=entry['cif_path'],
                    source_xyz=str((directory/'crystal_molecule.xyz').relative_to(ROOT)),
                    charge=entry['charge'],multiplicity=entry['multiplicity'],n_atoms=entry['n_atoms'],
                    excluded_lattice_components=entry['excluded_components_in_cell'],
                    source_doi=entry['source_doi'],experimental_observations=observations,
                    ground_state_numerically_complete=xtb['status']=='completed' and dft['status']=='completed',
                    negative_internal_modes=xtb['all_negative_internal_count'],
                    crystal_environment_calculated=False,
                    intrinsic_rates_from_plqy_lifetime_allowed=False,
                    intrinsic_rate_blockers=['Total PLQY includes an unmeasured population / sensitization efficiency',
                        'PLQY and decay excitation are missing or differ; do not assume condition equivalence'],
                    wavelength_result=None,plqy_result=None)
        for name in ['input.json','xtb.json','dft.json','crystal_molecule.xyz']:
            path=directory/name;sources[str(path.relative_to(ROOT))]=sha256_file(path)
        records.append(record)
    for model in models:
        if model['is_parent']:continue
        parent=next(r['calculation_id'] for r in models if r['candidate_id']==model['candidate_id'] and r['is_parent'])
        directory=ROOT/model['directory'];xtb=json.loads((directory/'xtb.json').read_text());dft=json.loads((directory/'dft.json').read_text())
        records.append(dict(calculation_id=model['calculation_id'],parent_id=parent,kind='designed_candidate',
            source_cif=None,source_xyz=str((directory/'xtb_optimized.xyz').relative_to(ROOT)),
            charge=0,multiplicity=6,n_atoms=model['n_atoms'],experimental_observations=[],
            ground_state_numerically_complete=xtb['status']=='completed' and dft['status']=='completed',
            negative_internal_modes=xtb['all_negative_internal_count'],crystal_environment_calculated=False,
            intrinsic_rates_from_plqy_lifetime_allowed=False,intrinsic_rate_blockers=['No measured optical values or experimentally determined candidate crystal structure'],
            wavelength_result=None,plqy_result=None))
        for name in ['xtb.json','dft.json','xtb_optimized.xyz']:
            path=directory/name;sources[str(path.relative_to(ROOT))]=sha256_file(path)
    references=[r for r in facts if r.get('entity_id')=='LIGAND:DPEPO_shared_reference']
    count={p:sum(any(v['property']==p for v in r['experimental_observations']) for r in records)
           for p in ['absorption_nm','emission_nm','plqy_pct','lifetime']}
    completed=sum(r['ground_state_numerically_complete'] for r in records)
    negative=sum(r['negative_internal_modes']>0 for r in records)
    statuses={'structure':('available',f'{len(inputs)} 个文献母体身份 / 完整分子 + {len(records)-len(inputs)} 个设计分子；候选尚无实测晶体环境'),
              'ground':('available',f'{completed} 个基态计算完成；{negative} 个分子有软负内模，不视为严格极小值'),
              'environment':('missing','CIF 存在；尚未计算嵌入 / 周期环境，未设置任意点电荷'),
              'multiplets':('prepared','原始 CIF 构型上的多重态样例路径；工具与活性空间需实际核验'),
              'absorption':('missing','待配体 / Mn / 电荷转移激发能、跃迁强度和谱形；d5 活性空间不能覆盖配体吸收'),
              'emission_geometry':('missing','待发光态归属、晶体环境和激发态几何'),
              'radiative':('missing','待 SOC 跃迁矩、发光态构型与子能级平均'),
              'nonradiative':('missing','待激发态 Hessian、振电耦合和温度依赖通道'),
              'sensitization':('partial','已有 DPEPO 配体能级的文献推算锚点；无传递效率或速率'),
              'observables':('gated','三态速率与发射谱峰读取入口已实现；真实输入未齐，不生成材料 PLQY / 波长'),
              'ranges':('gated','场景范围求解已实现；缺少有来源的参数变化与对应计算，尚无材料范围或统计覆盖率'),
              'validation':('partial',f'有来源的实验：吸收 {count["absorption_nm"]} / 发射 {count["emission_nm"]} / PLQY {count["plqy_pct"]} / 寿命 {count["lifetime"]} 个母体；条件仍逐项核对')}
    for path in protocol['paths']:
        path['status'],path['current_evidence']=statuses[path['id']]
    for record in records:
        job_directory=OUT/(protocol['pilot_run_directory'] if record['calculation_id']==protocol['pilot'] else record['calculation_id'])
        job=job_directory/'run.json'
        if job.exists():
            record['multiplet_job']=json.loads(job.read_text())
            sources[str(job.relative_to(ROOT))]=sha256_file(job)
            for name in ['input.json','protocol-attempt.json','active-space.json','reference-run.json','multiplets-run.json']:
                artifact=job.parent/name
                if artifact.exists():sources[str(artifact.relative_to(ROOT))]=sha256_file(artifact)
            if record['calculation_id']==protocol['pilot']:
                stage=next(p for p in protocol['paths'] if p['id']=='multiplets')
                state=record['multiplet_job']['status']
                stage['status']=state if state in ['running','prepared'] else 'partial'
                stage['current_evidence']='样例 '+record['calculation_id']+' / '+record['multiplet_job']['stage']+'：'+state+'；数值产物与物理解释分别核验'
    engine=OUT/'engine-verification/verification.json'
    if engine.exists():
        sources[str(engine.relative_to(ROOT))]=sha256_file(engine)
    for name in ['rates-template.json','spectrum-template.json','absorption-template.json','range-template.json']:
        sources[str((OUT/name).relative_to(ROOT))]=sha256_file(OUT/name)
    dump(OUT/'experimental_context.json',dict(molecules=records,benchmark=benchmark,shared_ligand_energy_references=references,
         note='References retain original reported/derived kinds and conditions. Missing conditions stay empty; do not duplicate shared ligand facts per molecule.'))
    dump(OUT/'status.json',dict(version=protocol['version'],paths=protocol['paths'],pilot=protocol['pilot'],
         generated_at_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
         runtime_status_scope='Snapshot of the last synchronized run receipts; not a live host probe',
         optical_observation_counts=count,ready_for_quantitative_plqy=0,ready_for_emission_peak=0,ready_for_absorption_peak=0))
    dump(OUT/'manifest.json',dict(input_sha256=sources,execution_script_sha256=sha256_file(__file__),
         output_sha256={name:sha256_file(OUT/name) for name in ['experimental_context.json','status.json']}))
    report=ROOT/'05_deliverables/cif_screen/photophysics'
    if not report.exists():report.symlink_to('../../04_models/photophysics',target_is_directory=True)
    elif report.resolve()!=OUT:raise ValueError('Photophysics report path is occupied')
    print(json.dumps(dict(molecules=len(records),optical_observation_counts=count,emission_peak_ready=0,plqy_ready=0),ensure_ascii=False))


def render_section():
    """Use the same checked evidence and path status as the calculation CLI."""
    context=json.loads((OUT/'experimental_context.json').read_text())
    status=json.loads((OUT/'status.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    benchmark=context['benchmark'];comparison=benchmark['comparison_only']
    source='api/source?path='+quote(benchmark['source_file'],safe='')+'#page='+str(benchmark['pdf_page'])
    benchmark_html=f'''<aside class="range-note"><h3>本轮限定：DPEPO–MnCl₂ · {escape(benchmark['structure_id'])}</h3>
<p>文献实验基准为固态、{benchmark['temperature_K']:g} K；发射光谱激发 {benchmark['emission_excitation_nm']:g} nm。对照值：发射峰 {comparison['emission_peak_nm']:g} nm、总 PLQY {100*comparison['total_plqy_fraction']:g}%、寿命 {1000*comparison['lifetime_s']:g} ms。<a href="{escape(source,quote=True)}" target="_blank" rel="noopener">原文第 {benchmark['pdf_page']} 页 ↗</a></p>
<p>303 nm 不沿用到未报道激发条件的 PLQY 或寿命；气氛与具体固体形态仍未知。实验数值只用于后续对照，不作为拟合输入。</p>
<p class="small">当前先用 {escape(protocol['calculation']['reference_basis'])} 准备参考轨道，审查后再扩展至 {escape(protocol['calculation']['target_basis'])}。同构型、同基组的积分须核对摘要后复用。孤立分子模型尚未包含晶格乙醇和堆积效应；上述温度与激发条件尚不是当前电子计算的输入。<a href="photophysics/{escape(protocol['calculation']['previous_attempt'],quote=True)}">此前大基组超时回执 ↗</a></p></aside>'''
    labels={'available':'已有产物','partial':'部分证据','missing':'待补齐','prepared':'路径已准备','running':'计算中','gated':'待输入'}
    paths=[]
    names={p['id']:p['name'] for p in status['paths']}
    for p in status['paths']:
        dependencies='、'.join(names[k] for k in p['requires']) or '起点'
        paths.append(f'''<details class="path-card" id="path-{escape(p['id'])}"><summary><span>{escape(p['name'])}</span><span class="path-status {escape(p['status'])}">{labels[p['status']]}</span></summary>
<p>{escape(p['current_evidence'])}</p><dl><dt>依赖</dt><dd>{escape(dependencies)}</dd><dt>方法</dt><dd>{escape(p['method'])}</dd><dt>应产生</dt><dd>{escape(p['output'])}</dd><dt>验收条件</dt><dd>{escape(p['gate'])}</dd></dl></details>''')
    rows=[]
    for record in context['molecules']:
        if record['kind']!='literature_parent':continue
        cells=[]
        for prop in ['absorption_nm','emission_nm','plqy_pct','lifetime','fwhm_wavenumber_cm-1']:
            values=[]
            for r in record['experimental_observations']:
                if r['property']!=prop:continue
                factor=100 if prop=='plqy_pct' else 1e6 if prop=='lifetime' else 1
                value=float(r['value'])*factor
                conditions=[]
                if r.get('temperature_K'):conditions.append(str(r['temperature_K'])+' K')
                elif r.get('temperature_text')=='room_temperature':conditions.append('室温，数值未报')
                else:conditions.append('温度未确认')
                if prop!='absorption_nm':conditions.append('激发 '+str(r['excitation_nm'])+' nm' if r.get('excitation_nm') else '激发未确认')
                if r.get('sample_state'):conditions.append(r['sample_state'])
                if r.get('solvent'):conditions.append(r['solvent'])
                link='api/source?path='+quote(r['source_file'],safe='')+'#page='+str(r['pdf_page'])
                values.append(f'<a href="{escape(link,quote=True)}" target="_blank" rel="noopener">{value:g}</a><small>{escape(" · ".join(conditions))}</small>')
            cells.append('<td>'+('<br>'.join(values) if values else '<span class="missing">未补齐</span>')+'</td>')
        rows.append('<tr><th scope="row">'+escape(record['calculation_id'])+'</th>'+''.join(cells)+'</tr>')
    return '''<section id="mechanism" aria-labelledby="mechanism-heading"><div class="section-heading"><span class="section-number">03</span><div><p class="eyebrow">MECHANISM → CALCULATION → EVIDENCE</p><h2 id="mechanism-heading">把结构接到吸收、发光与效率</h2></div></div>
<p class="mechanism-intro">先确认电子态与环境，再计算谱形和速率。每个环节都有输入、产物与验收条件；展开下方路径可查看。当前尚无通过验证的材料吸收峰、发射峰或 PLQY 计算值。</p>'''+benchmark_html+'''
<figure class="mechanism-figure"><figcaption>单中心、弱激发下的机理框架 · 示意不代表能级高低</figcaption>
<p class="excitation-branch">吸收光子 → 配体激发 / 直接 Mn 激发；分支与早期损失随激发条件变化</p>
<div class="mechanism-chain"><div><span class="eyebrow">LIGAND</span><h3>配体 S₁</h3><p>吸收 / 单重激发态</p><small>k<sub>S,loss</sub> → 其他发光或损失</small></div><span class="mechanism-arrow"><span>k<sub>ISC</sub></span><b aria-hidden="true">→</b></span><div><span class="eyebrow">SENSITIZER</span><h3>配体 T₁</h3><p>三重态 / 能量传递</p><small>k<sub>T,loss</sub> → 竞争通道</small></div><span class="mechanism-arrow"><span>k<sub>transfer</sub></span><b aria-hidden="true">⇄</b><span>k<sub>back</sub></span></span><div><span class="eyebrow">EMITTER</span><h3>Mn 发光四重态</h3><p>近似 ⁴T₁(G)，需计算归属</p><small>k<sub>r</sub> → 发光 · k<sub>nr</sub> → 非辐射</small></div></div>
<p class="mechanism-foot">Mn 高自旋基态约为 ⁶A₁。弱自旋禁阻跃迁需 SOC；配体与电荷转移激发需要相应活性空间，不能由仅含 Mn 3d 的模型代替。</p></figure>
<div class="optical-branches"><article><span class="method-index">吸收峰</span><h3>基态构型 → 激发谱</h3><p>激发能 + 跃迁强度 + 明确展宽与环境。分别检查配体吸收、Mn 跃迁与电荷转移；保留多个峰及归属。</p></article><article><span class="method-index">发射峰</span><h3>发光态弛豫 → 发射谱</h3><p>优化并跟踪发光态，加入振动与环境效应。垂直发射能、0–0 能和谱峰分开记录；同条件主峰才能比较斯托克斯位移。</p></article><article><span class="method-index">PLQY / 寿命</span><h3>速率竞争 → 光子产额</h3><p>按吸收分支求解 S₁、T₁ 与 Mn 布居，计入回传和损失。总 PLQY / 寿命不能直接当作本征辐射速率。</p></article></div>
<aside class="range-note"><h3>输出一个有依据的 range</h3><p>同一分子、同一谱带，在明确的构型、环境、方法或速率场景下重复计算；汇总峰位、PLQY 和寿命的最小值与最大值，并记录端点来自哪个场景。</p><p class="small">这是已计算场景的范围，不是谱宽，也不是不同吸收峰之间的跨度。未完成独立实验校准时，不报告“95% 预测区间”；输入不足时，范围保持空缺。</p><a href="photophysics/range-template.json" download>范围计算输入模板 ↓</a></aside>
<div class="path-grid">'''+''.join(paths)+'''</div>
<div class="source-block"><div><h3>计算路径可回读、可复算</h3><p>空白模板保留待补字段。所有速率需要来源和 s⁻¹ 单位；零值也需要理由。路径状态来自最近同步的回执，是生成快照。</p><a href="photophysics/protocol.json">机理与方法契约 ↗</a> · <a href="photophysics/status.json">路径状态与快照时间 ↗</a> · <a href="photophysics/README.md" download>复算说明 ↓</a></div><ul><li><a href="photophysics/rates-template.json" download>PLQY / 寿命输入模板 ↓</a></li><li><a href="photophysics/spectrum-template.json" download>发射谱输入模板 ↓</a> · <a href="photophysics/absorption-template.json" download>吸收谱输入模板 ↓</a></li><li><a href="photophysics/experimental_context.json" download>逐值实验依据与缺口 ↓</a></li><li><a href="photophysics/manifest.json" download>本轮来源摘要 ↓</a></li></ul></div>
<h3 class="anchor-heading">实验锚点：先核对条件，再比较计算</h3><p class="small">点击数值打开原文页。室温不擅自换成 298 K；溶液吸收和固体发光分别保留，不能直接拼成同环境斯托克斯位移。两个设计候选无实测值。</p>
<div class="tablewrap" role="region" aria-label="文献实验锚点，可横向滚动" tabindex="0"><table><caption>七个母体的原文数据；本轮补值单独留证，未加入冻结训练集。</caption><thead><tr><th scope="col">结构</th><th scope="col">吸收峰 / nm</th><th scope="col">发射峰 / nm</th><th scope="col">PLQY / %</th><th scope="col">寿命 / μs</th><th scope="col">FWHM / cm⁻¹</th></tr></thead><tbody>'''+''.join(rows)+'''</tbody></table></div>
<p class="table-note">谱宽保留原始波数单位。原报 PLQY 涵盖敏化及竞争通道；条件未知或不同的测量不强行合并。</p></section>'''


def range_observables(record):
    """Envelope of explicit, evaluated scenarios; never a statistical interval."""
    kind=record.get('kind')
    if kind not in ['kinetics','emission','absorption']:raise ValueError('Unknown range kind')
    scenarios=record.get('scenarios',[])
    if not 2<=len(scenarios)<=256:raise ValueError('Supply 2–256 explicit scenarios')
    if not record.get('rationale') or not record.get('axes'):
        raise ValueError('Scenario selection needs physical rationale and explicit varying axes')
    evaluated=[];identifiers=set();baseline=None
    axes=record['axes']
    if not isinstance(axes,list) or len(set(axes))!=len(axes) or any(not isinstance(a,str) or not a for a in axes):
        raise ValueError('Scenario axes must be distinct, nonempty names')
    window=record.get('band_window_nm')
    if kind!='kinetics' and (not isinstance(window,list) or len(window)!=2 or
            not all(isinstance(v,(float,int)) and not isinstance(v,bool) and np.isfinite(v) for v in window) or
            not 0<window[0]<window[1]):
        raise ValueError('Optical ranges require an explicit shared band_window_nm')
    for scenario in scenarios:
        name=scenario.get('id')
        if not name or name in identifiers:raise ValueError('Each scenario needs a unique id')
        identifiers.add(name)
        params=scenario.get('parameters',{})
        if set(params)!=set(axes) or any(params[a] in (None,'') for a in axes):
            raise ValueError('Every scenario must specify each varying axis: '+name)
        data=scenario['input']
        if baseline is None:baseline=data
        if data.get('structure_id')!=baseline.get('structure_id'):raise ValueError('Do not mix molecules in one range')
        for field in ['temperature_K','excitation_nm','sample_state','intensity_kind']:
            if data.get(field)!=baseline.get(field) and field not in axes:
                raise ValueError('Changed condition must be an explicit axis: '+field)
            if field in axes and params[field]!=data.get(field):
                raise ValueError('Scenario condition disagrees with its axis: '+field)
        if kind=='kinetics':result=kinetic_observables(data)
        else:
            if data.get('spectrum_kind')!=kind:raise ValueError('Scenario spectrum kind differs')
            if data.get('intensity_kind')!=baseline.get('intensity_kind'):
                raise ValueError('Use a common spectral-intensity convention for peak ranges')
            if not scenario.get('band_assignment') or scenario['band_assignment']!=scenarios[0].get('band_assignment'):
                raise ValueError('Peak ranges require the same assigned band, not different absorption bands')
            # Validate the complete spectrum before selecting the tracked band.
            spectrum_observables(data)
            selected=[i for i,v in enumerate(data['wavelength_nm']) if window[0]<=v<=window[1]]
            band=dict(data,wavelength_nm=[data['wavelength_nm'][i] for i in selected],
                      intensity=[data['intensity'][i] for i in selected])
            result=spectrum_observables(band)
            if len(result['peak_wavelengths_nm'])!=1:raise ValueError('Ambiguous tied peaks cannot define a tracked peak range')
        evaluated.append(dict(id=name,parameters=params,result=result))
    if all(e['parameters']==evaluated[0]['parameters'] for e in evaluated):
        raise ValueError('No scenario axis actually varies')
    fields=['plqy_fraction','mean_emission_time_s'] if kind=='kinetics' else ['peak_wavelength_nm']
    ranges={}
    for field in fields:
        values=[(e['id'],e['result']['peak_wavelengths_nm'][0] if field=='peak_wavelength_nm' else e['result'][field]) for e in evaluated]
        if any(v is None for _,v in values):
            ranges[field]=dict(status='undefined_in_some_scenarios');continue
        lower=min(values,key=lambda p:p[1]);upper=max(values,key=lambda p:p[1])
        ranges[field]=dict(minimum=lower[1],maximum=upper[1],minimum_scenario=lower[0],maximum_scenario=upper[0])
    return dict(status='conditional_scenario_envelope',kind=kind,structure_id=baseline['structure_id'],
                axes=axes,rationale=record['rationale'],ranges=ranges,scenarios=evaluated,
                band_window_nm=window if kind!='kinetics' else None,
                band_assignment=scenarios[0].get('band_assignment') if kind!='kinetics' else None,
                statistical_coverage=None,independently_validated=False,
                note='Envelope of only the evaluated scenarios, not guaranteed bounds of a continuous parameter space or a 95% prediction interval. Conditions varied as axes belong to the range definition. Bandwidth and a range of different spectral bands are distinct observables.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--rates',type=Path,help='Solve a supplied, provenance-bearing rate input instead of refreshing context')
    group.add_argument('--spectrum',type=Path,help='Read peaks from a supplied absorption or emission spectrum')
    group.add_argument('--range',dest='range_input',type=Path,help='Evaluate a provenance-bearing set of explicit scenarios')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--benchmark',action='store_true',help='Require the selected published benchmark conditions; never fill missing physics')
    args=parser.parse_args()
    if args.benchmark and not (args.rates or args.spectrum or args.range_input):
        parser.error('--benchmark requires --rates / --spectrum / --range')
    if args.rates or args.spectrum or args.range_input:
        if not args.output:parser.error('--rates / --spectrum / --range requires --output')
        source=args.rates or args.spectrum or args.range_input
        if source.resolve()==args.output.resolve():parser.error('Input and output must be different files')
        function=kinetic_observables if args.rates else spectrum_observables if args.spectrum else range_observables
        record=json.loads(source.read_text())
        if args.benchmark:
            benchmark=json.loads((OUT/'protocol.json').read_text())['benchmark']
            fixed=benchmark['fixed_conditions']
            if args.range_input and any(k in record.get('axes',[]) for k in fixed):
                raise ValueError('Benchmark conditions are fixed, not scenario axes')
            inputs=[s['input'] for s in record.get('scenarios',[])] if args.range_input else [record]
            for data in inputs:
                for key in fixed:
                    if data.get(key)!=benchmark[key]:raise ValueError('Benchmark condition differs: '+key)
                if data.get('spectrum_kind')=='emission' and data.get('excitation_nm')!=benchmark['emission_excitation_nm']:
                    raise ValueError('Benchmark emission requires its reported excitation')
        result=function(record)
        if args.benchmark:
            result['benchmark']=benchmark
            result['benchmark_protocol_sha256']=sha256_file(OUT/'protocol.json')
            result['comparison_status']='Conditions checked; no validation claim. Published PLQY/lifetime excitation and atmosphere remain unknown.'
        result['input_sha256']=sha256_file(source);result['execution_script_sha256']=sha256_file(__file__)
        dump(args.output,result)
    else:prepare()


if __name__=='__main__':main()
