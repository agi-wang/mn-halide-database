#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Render the current source-checked matrix and exploratory-series results."""
import csv
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
import numpy as np
import pandas as pd

from idem import atomic_write_text,sha256_file
from refine_optical_channels import historical_input_valid

ROOT=Path(__file__).resolve().parents[1]
MATRIX=ROOT/'03_features/research_matrix'
EDA=ROOT/'04_models/research_exploration'
REPORT=ROOT/'05_deliverables/cif_screen'
LABELS={'emission_nm':'发射峰','plqy_pct':'PLQY','lifetime':'寿命','fwhm_nm':'半峰宽 / nm','fwhm_wavenumber_cm-1':'半峰宽 / cm⁻¹',
    'bond_angle_variance_deg2':'原报角方差','bond_length_distortion':'原报键长畸变','huang_rhys_S':'黄昆因子 S','crystal_field_10Dq_cm-1':'原报 10Dq',
    'crystal_field_Dq_over_B':'原报 Dq/B','racah_B_cm-1':'Racah B','racah_C_cm-1':'Racah C','dft_gap_eV':'作者 DFT 带隙','optical_gap_eV':'光学带隙',
    'thermal_fit_energy_meV':'热拟合能量（作者称结合能）','thermal_quenching_activation_meV':'热猝灭活化能','phonon_fit_energy_meV':'拟合有效声子能量',
    'nearest_Mn_Mn_A':'原报最近 Mn–Mn','ligand_singlet_energy_cm-1':'共享配体 S₁ 能量','ligand_triplet_energy_cm-1':'共享配体 T₁ 能量',
    'ligand_singlet_triplet_gap_cm-1':'共享配体 S₁–T₁ 差','mn_excited_term_energy_cm-1':'共享估算 Mn 激发项能量'}


def checked(folder):
    manifest=json.loads((folder/'manifest.json').read_text())
    for root,hashes in [(ROOT,manifest['input_sha256']),(folder,manifest['output_sha256'])]:
        for p,h in hashes.items():
            valid=historical_input_valid(p,h) if root==ROOT else sha256_file(root/p)==h
            if not valid:raise ValueError('Research matrix artifact changed: '+p)


def table(headers,rows,table_id=''):
    return '<div class="tablewrap"><table'+(' id="'+table_id+'"' if table_id else '')+'><thead><tr>'+''.join('<th>'+escape(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def research_sections(svg,figblock):
    checked(MATRIX);checked(EDA)
    summary=json.loads((MATRIX/'summary.json').read_text());analysis=json.loads((EDA/'summary.json').read_text())
    if not json.loads((EDA/'validation.json').read_text())['all_passed']:raise ValueError('Research artifact audit has not passed')
    facts=pd.read_csv(MATRIX/'facts_long.csv',keep_default_na=False);materials=pd.read_csv(MATRIX/'material_matrix.csv',keep_default_na=False)
    associations=pd.read_csv(EDA/'associations.csv');selection=pd.read_csv(EDA/'exploratory_selection.csv');pair=pd.read_csv(EDA/'series_pairs_audit.csv',keep_default_na=False,dtype=str)
    for name,target in [('research_matrix',MATRIX),('research_exploration',EDA)]:
        link=REPORT/name
        if not link.exists():link.symlink_to('../../'+str(target.relative_to(ROOT)),target_is_directory=True)
        elif link.resolve()!=target:raise ValueError('Research report link occupied')
    wordlink=MATRIX/'source_word.docx'
    if not wordlink.exists():wordlink.symlink_to('../../08_new_data/1028_MLv.s.文献验证/使用说明.docx')
    def save(name,fig):
        fig.tight_layout(pad=1.7);p=REPORT/'figures'/(name+'.svg');fig.savefig(p,metadata={'Date':None});plt.close(fig);t=p.read_text();svg[name]=t[t.index('<svg'):]
    properties=sorted(set(facts.property),key=lambda x:(x not in {'emission_nm','plqy_pct','lifetime','fwhm_nm'},x))
    entity_ids=materials.entity_id.tolist();grid=np.zeros((len(entity_ids),len(properties)))
    for i,eid in enumerate(entity_ids):
        for j,prop in enumerate(properties):
            kinds=set(facts[(facts.entity_id==eid)&(facts.property==prop)].value_kind)
            grid[i,j]=3 if 'reported_computation' in kinds else 2 if 'reported_derived' in kinds else 1 if 'reported_measurement' in kinds else 0
    fig,ax=plt.subplots(figsize=(14,12));cmap=ListedColormap(['#eeeae0','#58785b','#325f75','#a88740']);im=ax.imshow(grid,aspect='auto',interpolation='nearest',cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4))
    ax.set_xticks(range(len(properties)),[LABELS.get(p,p) for p in properties],rotation=65,ha='right',fontsize=8)
    ax.set_yticks(range(len(entity_ids)),[e.replace('STRUCT:','').replace('MATERIAL:','').replace('LIGAND:','共享配体:') for e in entity_ids],fontsize=6)
    ax.set_title(f'{len(entity_ids)} 个身份单元 × {len(properties)} 类参数 · 仅表示有无与来源类型')
    cb=fig.colorbar(im,ax=ax,ticks=[0,1,2,3],fraction=.025,pad=.02);cb.ax.set_yticklabels(['缺失','实验报告','作者推算/拟合','作者计算'])
    save('research_matrix_coverage',fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    specs=[('emission_nm','mn_contact_mean',False,'Mn 接触数代理','发射峰 / nm'),('emission_nm','mn_angle_variance_mean',True,'CIF 角方差 Σ/5 / deg²','发射峰 / nm'),
        ('plqy_pct','mn_angle_variance_mean',True,'CIF 角方差 Σ/5 / deg²','PLQY / %'),('plqy_pct','density_g_cm3',False,'晶体密度 / g·cm⁻³','PLQY / %')]
    colors={'Cl':'#58785b','Br':'#b65330','I':'#746781','Cl;Br':'#a88740'}
    for ax,(prop,feature,tetra,xlabel,ylabel) in zip(axes.flat,specs):
        d=selection[selection.property==prop]
        if tetra:d=d[d.pure_tetrahedron]
        d=d[np.isfinite(d[feature])]
        for halide,g in d.groupby('halide_class'):
            y=g.value*100 if prop=='plqy_pct' else g.value
            ax.scatter(g[feature],y,s=42,alpha=.8,color=colors.get(halide,'#6f8582'),label=f'{halide} · n={len(g)}',edgecolors='white',linewidths=.6)
        scope='pure_MnX4' if tetra else 'all_AB';m=associations[(associations.property==prop)&(associations.scope==scope)&(associations.feature==feature)].iloc[0]
        ax.set_title(('仅四接触 MnX₄' if tetra else '全部选定 A/B')+f" · n={len(d)} · ρ={m.rho_material:.2f} · q={m.q_bh:.3f}",fontsize=10)
        ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(alpha=.2);ax.legend(fontsize=7,frameon=False)
    save('research_color_efficiency',fig)
    comparisons=pd.read_csv(EDA/'verified_series_property_comparisons.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    # Display differences in fixed light-to-heavy halide direction, not CSV order.
    for n,series_id in enumerate(['S2886','S2252']):
        for ax,prop,scale in [(axes[0],'emission_nm',1),(axes[1],'plqy_pct',100)]:
            r=comparisons[(comparisons.series_id==series_id)&(comparisons.property==prop)].iloc[0]
            reverse=series_id=='S2886';y=[r.right_value,r.left_value] if reverse else [r.left_value,r.right_value]
            ax.plot([0,1],np.asarray(y)*scale,marker='o',linestyle='-' if r.strict_conditions else '--',color=['#325f75','#b65330'][n],label=['DPEPO · Cl→Br','OPNOO · Br→I'][n])
            for x,v in zip([0,1],np.asarray(y)*scale):ax.annotate(f'{v:g}',(x,v),xytext=(5,5),textcoords='offset points',fontsize=8)
        axes[0].set_ylabel('发射峰 / nm');axes[1].set_ylabel('PLQY / %')
    for ax in axes:ax.set_xticks([0,1],['较轻配位卤素','较重配位卤素']);ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
    axes[0].set_title('实线：明确匹配条件；虚线：有条件比较',fontsize=10);axes[1].set_title('效率对照仍缺数值温度或专属激发的完整匹配',fontsize=10)
    save('research_verified_contrasts',fig)
    coverage_table=table(['参数','事实数','身份单元','有 CIF 的身份单元','位点参数行'],[[LABELS.get(r['property'],r['property']),r['facts'],r['materials'],r['linked_CIF_materials'],r['site_facts']] for r in summary['coverage']])
    word=pd.read_csv(MATRIX/'word_claim_review.csv',keep_default_na=False)
    word_table=table(['材料','字段','Word 原值','采纳值','处置','对应事实 ID'],word[['material_id','field','word_value','accepted_value','status','fact_ids']].values.tolist(),'word-review-table')
    # An offline searchable facts table; long evidence is available on demand.
    rows=[]
    for r in facts.to_dict('records'):
        if r['source_file'].endswith('.pdf'):
            source='<a href="/api/source?path='+quote(r['source_file'])+'#page='+str(r['pdf_page'])+'" target="_blank" rel="noopener">PDF p'+str(r['pdf_page'])+'</a>'
        else:source='<a href="research_matrix/source_word.docx" download>Word／SI嵌图</a>'
        conditions='；'.join(label+str(r[k])+unit for k,label,unit in [('temperature_K','T=',' K'),('temperature_text','',''),('excitation_nm','激发=',' nm'),('monitoring_nm','监测=',' nm'),('sample_state','','')] if str(r[k])) or '条件缺失'
        cells=[r['entity_id'],LABELS.get(r['property'],r['property']),f"{r['value']:g} {r['unit']}",r['value_kind'],r['site_label'] or '材料／共享参考',conditions,r['fact_id']]
        condition_evidence=''.join('<p><a href="/api/source?path='+quote(e['source_file'])+'#page='+str(e['pdf_page'])+'" target="_blank">条件依据 p'+str(e['pdf_page'])+'</a> · '+escape(e['purpose'])+'</p><blockquote>'+escape(e['quote'])+'</blockquote>' for e in json.loads(r['condition_evidence_json']))
        rows.append('<tr data-property="'+r['property']+'" data-kind="'+r['value_kind']+'">'+''.join('<td>'+escape(str(v))+'</td>' for v in cells)+'<td>'+source+'<details><summary>证据与定义</summary><p>'+escape(r['definition'])+'</p><p>'+escape(r['notes'])+'</p><blockquote>'+escape(r['evidence'])+'</blockquote><p>测量方案：'+escape(r['method'] or '未确认')+'；气氛：'+escape(r['atmosphere'] or '未确认')+'</p>'+condition_evidence+'</details></td></tr>')
    facts_table='<div class="tablewrap"><table id="research-facts"><thead><tr>'+''.join('<th>'+t+'</th>' for t in ['身份单元','参数','值与单位','来源类型','层级／位点','温度／激发／样品','事实 ID','来源'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></div>'
    downloads=' · '.join('<a href="research_matrix/'+name+'" download>'+label+'</a>' for name,label in [('structure_matrix.csv','15,850条结构矩阵'),('mn_site_descriptors.csv','30,293条Mn位点描述符'),
        ('material_matrix.csv','材料级稀疏矩阵'),('observation_matrix.csv','逐观察结构／性质矩阵'),('facts_long.csv','175条有来源事实'),('word_claim_review.csv','Word逐项复核'),('condition_recoveries.csv','按原文恢复条件的记录'),('series_condition_review.csv','5组逐观察测量方案复核'),('material_reference_links.csv','共享配体参考连接'),('training_usage.csv','训练用途与泄漏限制'),('schema.json','参数定义／单位／连接规则'),('manifest.json','输入输出指纹')])
    matrix_html=f'''<section id="research-matrix"><div class="section-head"><span>04h</span><h2>结构—电子与振动参数—光物理性质矩阵</h2></div>
<p class="small">本节为2026-11-02研究快照，按实时文件或冻结输入逐项核对指纹；当前扩展监督集与模型见04f。</p>
<p class="section-sub">{summary['structure_rows']:,} 条结构输入、{summary['mn_sites']:,} 个 Mn 非对称单元位点；{summary['material_entities']} 个有文献事实的身份单元（含缺 CIF 材料与共享配体参考），{summary['facts']} 条事实、{summary['properties']} 类参数。</p>
<div class="note"><p><strong>矩阵保留稀疏性、来源与物理定义。</strong>{summary['optical_facts']} 条实验报告、39 条作者推算／拟合参数、1 条作者 DFT 带隙分别存储；没有把计算值写成实验值。原103条通道规范观察保持不变；并入文献种子中另外15条光学事实，再新增复核17条光学事实，形成135条实验报告。4条共享电子能量参考单独存储并通过12条关系连接3个材料，未复制成独立标签，也未改动此前模型的训练集。</p></div>
<p>结构矩阵覆盖全库，材料矩阵按身份保留各参数的值集合与事实 ID；逐观察矩阵连接已确认 CIF 的结构特征，并保留光学温度与衍射温度之差。电子／振动参数通过同材料的参考 ID 连接，<strong>不意味着同温度、同激发或同一次实验</strong>。缺失值为空，不用均值或模型预测补齐，也不为了得到完整行而删除所有稀疏材料。</p><p><strong>完整物理链条仍很少：</strong>同时有自身电子参数、S／声子拟合、光学事实和已连接CIF的材料只有{summary["own_electronic_and_vibration_and_optical_CIF_entities"]}个；这只是材料层面的覆盖，仍不代表条件匹配。共享配体参考不算作多个材料独立测得的电子参数。</p>
{figblock('research_matrix_coverage','颜色只表示数据来源类型与有无，不表示数值大小或准确度；同材料多位点与多条件仍单独保留。')}
<details><summary>查看22类参数的覆盖、CIF对应与位点行数</summary>{coverage_table}</details>
<h3>Word 数值及嵌图的核对结果</h3><p>正文与六张嵌图逐项复核，共 {summary['word_claims']} 项记录。236.1 ms 按主文图修正为236.1 µs；表S4的236.06 µs视为同实验更高精度／四舍五入来源，不再制造一个样本。22.32 deg²和1.4×10⁻⁵只对应表中某个 Mn 位点，不再冒充全材料唯一畸变；三个报告位点均保留，且不假定表中 Mn1/Mn2/Mn3 自动对应 CIF 原子标签。</p>
<p>表S4把525／555 nm列在λex标题下，与主文PL图的发射标记不一致，记录为表头冲突，未据此填激发波长。Y3表中75%与摘要74.5%作为同一观察的四舍五入来源；B、C与10Dq分别命名，Dq/B也不换成10Dq/B。S、热拟合能量与热猝灭活化能保留各文献的拟合含义，完整SI和拟合原始数据缺失处继续标明。</p>
<details><summary>展开Word逐项原值、采纳值、纠正与来源记录</summary>{word_table}</details>
<p><a href="research_matrix/source_word.docx" download>原始Word</a> · <a href="research_matrix/evidence/image3.png" target="_blank">Word表1原图</a> · <a href="research_matrix/evidence/image6.png" target="_blank">Word表S4原图</a></p>
<h3>检索事实与原文</h3><div class="filterbar"><label>编号／材料／参数<input id="research-search" type="search" placeholder="例如7133836、Racah、huang"></label><label>参数<select id="research-property"><option value="">全部参数</option>{''.join('<option value="'+p+'">'+escape(LABELS.get(p,p))+'</option>' for p in properties)}</select></label><label>来源类型<select id="research-kind"><option value="">全部类型</option><option value="reported_measurement">实验报告</option><option value="reported_derived">作者推算／拟合</option><option value="reported_computation">作者计算</option></select></label></div><p id="research-count" class="small" role="status"></p>{facts_table}
<p class="small">表内温度／激发依次保留原字段；缺失未补。CSV沿用plqy_pct字段名，但数值按unit=fraction存0–1；报告图和百分数对照才乘100。寿命规范为秒，原单位另存。FWHM 的 cm⁻¹ 与 nm 是不同字段，没有用单点线性换算制造精确带宽。共享配体能量只存一份，没有复制为多个独立晶体监督标签。</p>
<h3>训练时怎样使用</h3><p>CIF几何描述符可以作为结构输入；报告的B/C/Dq、S和声子参数优先作为辅助预测目标或机制证据。部署时若只有候选CIF，不能把事后实测光谱拟合出的参数当已知输入；由待预测发射反算的B或由同一带宽曲线拟合的S不能用于证明独立预测成功。本轮没有重训、填造物性或计算kr/knr；后续训练须按论文／家族分组，仅对存在且定义一致的目标计算损失。</p><p>{downloads}</p></section>'''
    verified=pair[pair.primary_identity_verified=='True']
    pair_table=table(['系列','左结构','右结构','周期维数／有限核数一致','空间群一致','衍射温度近似匹配','身份依据'],[
        [r.series_id,r.left_structure_id,r.right_structure_id,r.periodic_framework_same,r.same_space_group,r.diffraction_temperatures_within_5K,r.source_evidence_scope] for r in verified.itertuples()],'verified-series-table')
    compare_table=table(['系列','性质','左结构／值','右结构／值','单位','对照准入等级'],[
        [r.series_id,LABELS.get(r.property,r.property),str(r.left_structure_id)+' / '+f'{r.left_value:g}',str(r.right_structure_id)+' / '+f'{r.right_value:g}',r.unit,{'A_numeric_temperature':'A：数值温度匹配','B_common_reported_room_temperature':'B：原文共同室温方案，数值T未知','C_conditions_incomplete_or_different':'C：条件缺失／不同，不入对照'}[r.comparison_tier]] for r in comparisons.itertuples()])
    conditional=pd.read_csv(EDA/'supplied_paper_conditional_contrasts.csv')
    conditional_table=table(['材料对','变化','发射差 / nm','PLQY差 / 百分点','带宽差 / nm','限制'],[
        [r.left_material+' → '+r.right_material,r.change,f'{r.emission_delta_nm:g}',f'{r.plqy_delta_percentage_points:g}',f'{r.fwhm_delta_nm:g}','条件／晶型／结构温度未完全匹配，非单因素因果效应'] for r in conditional.itertuples()])
    series_rows=list(csv.DictReader((EDA/'series_audit_229.csv').open()))
    series_table=table(['系列','成员','有CIF成员','准入候选','结构支持对数','原文核验对数','状态'],[
        [r['series_id'],r['members'],r['members_with_CIF'],r['structure_candidates'],r['structure_supported_pairs'],r['primary_verified_pairs'],
         {'primary_verified_pair_available':'已核验结构对照','structure_supported_needs_primary_review':'连接支持，待原文身份核查','insufficient_comparability':'证据不足或存在混杂','primary_reviewed_comparison_on_hold':'已核查，编号／光学映射证据缺失，暂缓对照'}[r['status']]] for r in series_rows],'series-229-table')
    assoc_table=table(['性质','分析范围','结构特征','结构数','论文数','材料ρ','每文献一个代表点ρ','论文代表点置换p','全73项BH q','温度未知数'],[
        [LABELS.get(r.property,r.property),r.scope,r.feature,r.n_structures,r.n_papers,f'{r.rho_material:.3f}',f'{r.rho_one_representative_per_paper:.3f}',f'{r.p_paper_permutation:.4f}',f'{r.q_bh:.4f}',r.missing_temperature] for r in associations.itertuples()])
    eda_downloads=' · '.join('<a href="research_exploration/'+p+'" download>'+label+'</a>' for p,label in [('series_audit_229.csv','229组逐组结论'),('series_members.csv','649成员检查'),('series_pairs_audit.csv','1,084对逐对检查'),
        ('primary_series_identity_reviews.json','原文身份与拓扑证据'),('verified_series_property_comparisons.csv','11项性质对照'),('supplied_paper_conditional_contrasts.csv','Word相关材料条件对照'),('associations.csv','73项探索统计'),('exploratory_selection.csv','各性质代表点与筛选'),('policy.json','准入与统计口径'),('validation.json','独立产物审计')])
    series_html=f'''<section id="series-research"><div class="section-head"><span>04i</span><h2>229组候选系列复核与颜色／效率探索</h2></div>
<p class="section-sub">229组、649成员、295个不同CIF引用；枚举1,084个成员对，检查身份、计量、无序、周期连接、配位、空间群、结构温度及性质测量条件。</p>
<div class="note"><p><strong>当前12组／16个结构对通过身份与结构核查，其中包含作者摘要＋原始CIF级证据；来源层级逐对列出。</strong>原先8组待核查已逐组处理：7组结构身份确认，1组／1对因原文编号与光学映射不足暂缓。216组仍不足。光学对照另筛出3组／7个晶体／6项性质比较：A类数值温度匹配1项，B类原文共同室温方案5项；B类不冒充精确等温。三端系列的两两比较共用端点，不是独立重复。</p></div>
<p>对A/B有序结构，以两种共价半径阈值检查有机组分连接、H附着、每Mn计量，执行图同构核对；再检查含Mn配位框架的周期维数与有限簇核数。只有化学式相同、局部配位相同或空间群相同都不够。连接推断不等于完整键级／形式电荷证明，原文全文、作者摘要与原始CIF的证据层级明确区分；未落实化合物编号或链手性的组合仍暂缓。结构温度差≤5K只是筛选容差，不宣称精确等温。</p>
<h3>已核验的结构对照</h3>{pair_table}
<p>两个典型排除：S0983的冠醚组合改变了Mn／配体计量及配位环境；S1181虽有相同有机骨架和局部四配位，主文却明确Br为双核、I为配位聚合物，周期图也检出差异。这类材料仍可研究“拓扑响应”，但不能混入固定框架的纯卤素效应。</p>
<h3>颜色与效率的系列内对照</h3>{compare_table}
{figblock('research_verified_contrasts','实线仅用于明确匹配的光学条件；虚线为条件尚不完整的对照。没有把同一系列的各对当成多个独立因果重复。')}
<p>DPEPO系列Cl→Br：同为298K、303nm激发的峰位507→502nm；表中PLQY32→70%、寿命2.2→0.5ms，但效率／寿命的专属激发没有从发射图借用。OPNOO系列Br→I：峰位520→515nm时激发分别350／270nm；PLQY58→84%都用365nm，但温度只报r.t.；寿命173→93µs都用265nm、监测各自Mn峰。它们支持提出配位卤素、敏化和非辐射路径假设，尚不能独立分离SOC与其他变化的贡献。</p>
<details><summary>查看Word相关材料的5项有条件对照</summary>{conditional_table}</details>
<p>Y1／Y2同为577nm，PLQY39%／21%；Y3／Y4同为570nm，74.5%／48%。这些现象表明峰位相同并不保证效率相同，但属性专属条件、晶相／堆积以及Y3低温且无序的CIF均有混杂，不能把差值全部解释成单一有机卤素效应。</p>
<h3>全库审核子集：哪些关联更清楚</h3>
<p>每个结构／性质按预先声明的顺序取一个代表观察：优先明确283–313K，其次室温文字，再未知温度；不对标签取均值，明确低温／高温点、未定位变温讨论和ns寿命不进入这份室温优先分析。选中发射25、PLQY22、µs/ms寿命24、nm带宽9个结构；它们仍含条件缺失。</p>
{figblock('research_color_efficiency','ρ为材料代表点Spearman相关；p在每篇论文取一个按结构ID排序的代表点后做4,999次置换，q对全部73项敏感性分析做BH校正。没有按结果选择论文代表点。')}
<p><strong>颜色：</strong>全部A/B代表点中，Mn接触数与平均接触距离分别与峰位呈ρ≈0.64／0.74，论文代表点检验的全局q约0.037／0.015。它们可能同时反映配位类型、配体和卤素差异，不能解释为单独拉长一根键就会红移。限定四接触MnX4后，平均距离相关降到ρ≈0.08；角方差呈ρ≈0.72的趋势，但只有13个结构／12篇论文，校正q≈0.31。仅MnBr4的峰位代表结构只有5个，未强做正式检验。因此角度畸变是值得补数的假设，尚未成为跨家族定律。</p>
<p><strong>效率：</strong>当前静态几何／密度代理与PLQY没有通过同口径多重校正的关系。不能因此断言堆积或刚性无作用；我们尚缺可比的电子态、振动、敏化与非辐射量。Word的S与B/C/Dq等覆盖很少，且部分拟合定义未统一，没有把4个S值合成一个“普适阈值”回归，也没有用反解的B证明发射预测。</p>
<details><summary>展开73项关联、论文独立性敏感性与BH校正结果</summary>{assoc_table}</details>
<h3>下一步优先补哪些证据</h3><ol><li>优先补S1190的主文／SI编号映射；S3734／S4306已补做含手性符号的周期胞图核对，作为对离子结构对照；光学方面补DPEPO的QY／寿命专属激发、S1683的Br衰减采集条件及S2272的分通道SI表。已找到的条件和剩余缺口见04j。</li><li>为同一配位／卤素内的角畸变增加独立家族与明确条件，优先补CIF有序性和晶相，而非复制多位点光学标签。</li><li>围绕“颜色与效率能否分别调控”补统一方法的激发态／SOC、配体能级与振动锚点；将计算、拟合和实验分别建任务，保留当前简单基线作对照。</li></ol>
<details><summary>逐组查看全部229组的筛选结论</summary>{series_table}</details><p>{eda_downloads}</p>
<pre class="cmd"><code>python3 scripts/build_research_matrix.py
python3 scripts/review_series_stereochemistry.py
python3 scripts/analyze_research_series.py
python3 scripts/audit_research_exploration.py
python3 scripts/build_cif_analysis_report.py</code></pre>
<p class="small">本轮是来源复核与探索性分析，没有新模型训练、因果效应估计、全库光学填值或新DFT计算。当前训练入口仍是04f的103条规范观察；新增研究矩阵事实须按身份、条件、定义和任务重新准入后再用于重训。</p></section>'''
    followup=json.loads((EDA/'series_followup_identity_reviews.json').read_text())
    chinese_identity={
        'S0797':('消旋脯氨酸单核Mn配合物','确认Br/I；Cl仍为C级无序结构。摘要与原始CIF共同支持，主文全文未取得。'),
        'S1163':('三齿Schiff碱MnN3X2，5Cl／6Br','确认同构五配位；5Cl=CCDC2486404、6Br=2486405。主文6Br元素分析式疑似笔误，按CIF及C/H/N百分数核对。'),
        'S1190':('0D盐，原始CIF块nn1／nn2','暂缓：摘要不足以映射原文化合物编号与光学表；另一个Cl结构是1D且计量不同，I结构温度也不同。'),
        'S1212':('terpy五配位Mn配合物','确认Br/I三角双锥对照；Cl为四方锥且空间群不同，排除固定几何比较。只有EPR／结构来源，未确认光学标签。'),
        'S1466':('cis-[Mn(tpa)X2]八面体','确认298K的Cl/I；Br的CIF为193K。来源中的零场分裂D属于基态自旋参数，不是光学Dq。'),
        'S1656':('cis-[MnX(dpa)2(H2O)]X','两篇开放原文及晶体表均已读取；200K、相同cis-N4XO，可做结构比较，未报告可挂载的光物理标签。'),
        'S3734':('丙氨酸MnO6链，CIF块8／9／10','确认结构对照：卤素仅为对离子；全胞alpha-C两种几何手性符号各2，含符号的3×3×3周期胞图在两种成键阈值下同构。原文光学编号未映射，不挂光学值。'),
        'S4306':('另一计量的丙氨酸MnO6链，CIF块3／4','确认结构对照：卤素仅为对离子；两端alpha-C同号，含手性符号的周期胞图同构；原报Flack分别−0.028(7)、−0.03(4)。不赋予未核实的CIP标签，与S3734分开。')}
    identity_rows=[]
    for sid,r in followup.items():
        name,conclusion=chinese_identity[sid]
        links=' · '.join('<a href="'+escape(e['source_url'],quote=True)+'" target="_blank" rel="noopener">来源'+str(i+1)+'</a>' for i,e in enumerate(r['sources']))
        identity_rows.append('<tr><td>'+sid+'</td><td>'+escape('; '.join(r['ids']))+'</td><td>'+name+'</td><td>'+('结构身份确认' if r['status']=='confirmed_structure_family' else '已核查，暂缓对照')+'</td><td>'+conclusion+'</td><td>'+escape(r['scope'])+'<br>'+links+'</td></tr>')
    identity_table='<div class="tablewrap"><table id="followup-eight"><thead><tr>'+''.join('<th>'+h+'</th>' for h in ['系列','实际CIF','材料身份','结论','比较边界／缺口','实际证据范围'])+'</tr></thead><tbody>'+''.join(identity_rows)+'</tbody></table></div>'
    shortlist=pd.read_csv(EDA/'optical_control_shortlist.csv',dtype={'left_structure_id':str,'right_structure_id':str})
    indexed=facts.set_index('fact_id')
    control_rows=[]
    for r in shortlist.itertuples():
        a,b=indexed.loc[r.left_fact_id],indexed.loc[r.right_fact_id]
        scale=1e6 if r.property=='lifetime' else 100 if r.property=='plqy_pct' else 1
        unit='µs' if r.property=='lifetime' else '%' if r.property=='plqy_pct' else r.unit
        monitoring=str(a.monitoring_nm)+' / '+str(b.monitoring_nm) if r.property=='lifetime' else '不适用／未报告'
        control_rows.append([r.series_id,LABELS.get(r.property,r.property),r.left_structure_id+' / '+f'{r.left_value*scale:g} '+unit,
            r.right_structure_id+' / '+f'{r.right_value*scale:g} '+unit,'A：明确数值温度' if r.strict_conditions else 'B：共同r.t.文字方案',
            str(a.temperature_K)+' K' if r.strict_conditions else '原报室温；数值未知',str(a.excitation_nm)+' nm',monitoring])
    control_table=table(['系列','性质','左结构／值','右结构／值','等级','温度','共同激发','寿命监测左／右 / nm'],control_rows,'optical-controls-table')
    conditions=pd.read_csv(MATRIX/'series_condition_review.csv',keep_default_na=False)
    condition_table=table(['系列','观察ID','测量方案ID','方法／设备','气氛','仍未确认'],conditions[['series_id','fact_id','protocol_id','method','atmosphere','remaining']].values.tolist(),'series-condition-table')
    followup_downloads=' · '.join('<a href="research_exploration/'+p+'" download>'+label+'</a>' for p,label in [
        ('followup_8_series.csv','8组逐项结论'),('series_followup_identity_reviews.json','身份与来源范围'),('series_condition_reviews.json','属性专属条件及原文定位'),
        ('optical_control_shortlist.csv','6项光学对照'),('optical_control_materials.csv','7个光学对照晶体'),('structure_electronic_control_pairs.csv','16对结构／电子参数候选'),('alanine_chain_stereochemistry.json','丙氨酸手性与周期胞链图核对')])
    followup_html=f'''<section id="series-followup"><div class="section-head"><span>04j</span><h2>8组身份追核与5组测量条件补全</h2></div>
<p class="section-sub">本轮8组逐组复核：7组结构身份确认，1组列明缺失证据并暂缓；既有5组按性质复核10份测量方案、21条观察。没有新增或复制光学数值，当前研究矩阵仍为175条事实。</p>
<div class="note"><p><strong>能做光学对照的当前清单：{analysis['optical_control_materials']}个真实晶体、{analysis['optical_control_series']}组、{analysis['optical_control_comparisons']}项性质比较。</strong>A类1项保留明确数值温度匹配；B类5项有原文共同室温方案、属性专属激发和样品／发光带依据，但数值温度仍为空。其余5项性质比较因条件不完整或激发不同不准入。</p></div>
<h3>8组身份与排除理由</h3>{identity_table}
<p>证据层级如实标注：S1163的开放主文已在线读取并保存短摘录；S1656的两篇原始全文／晶体表已通过PMC归档XML取得。S3734／S4306另由原始CIF补做alpha-C几何手性符号与3×3×3周期胞链图同构，采用1.15／1.25两种半径阈值；不是仅凭相同空间群放行，也不宣称无限周期网的等价定理。其余部分只有作者摘要和原始CIF，主文或SI仍有访问缺口。<strong>“身份确认”不等于“所有原文全文均已取得”，更不等于已有可比发光实验。</strong>S3734／S4306的第一配位圈只有O，不能从其Cl／Br／I对离子变化直接推导Mn—X晶体场效应。</p>
<h3>实际可用的光学对照</h3>{control_table}
<p>S2016的三对寿命比较来自同一Cl／Br／I系列：290nm激发、530nm监测，室温固体，MCS、单指数拟合。OPNOO的PLQY统一365nm激发；寿命统一265nm激发，监测分别跟随520／515nm的Mn发光带，并未把监测差异隐藏。DPEPO峰位对照仍为298K、303nm激发。</p>
<p>A/B是本节光学条件等级，与周期图结构质量A/B是不同字段。B类没有放宽“未知等于未知”的规则：只有可定位到同一原文共同测量方案的明确r.t.文字才准入；没有把r.t.改写为298K。三端系列共用端点，6项比较不能当6个独立系列。</p>
<h3>5组条件复核后，哪些仍缺</h3><ul><li>DPEPO：补入PL、PLQY与寿命各自设备和方法；PLQY／寿命的专属激发仍未确认，不能借用PL的303nm。</li><li>S1683：室温固体、惰性气氛、MCS与单指数衰减可确认；Br寿命激发／监测仍缺，不复制Cl旧记录的377／508nm。Cl旧设置本轮未获独立再确认。</li><li>S2016：寿命290／530nm已落实；Br的22%量子产率没有对应Cl／I数值，也不能借用寿命激发条件。</li><li>OPNOO：量子产率365nm与寿命265nm分开；峰位／带宽的Br350与I270nm激发不同，仍不作为同激发颜色对照。</li><li>S2272：Br约510nm绿色带可定位到375nm激发、晶体／惰性保存；红带归属仍是作者假设，SI表未取得，不填精确温度、红带寿命或通道分辨PLQY。</li></ul>
<details><summary>21条观察的方法、气氛与未决字段</summary>{condition_table}</details>
<p>{followup_downloads} · <a href="research_matrix/series_condition_review.csv" download>逐观察条件变更／原文依据</a> · <a href="research_matrix/condition_recoveries.csv" download>全部有依据的条件恢复记录</a></p>
<p class="small">结构／电子参数候选可用于选计算锚点；当前没有把EPR的基态零场分裂D当成激发态Dq、发射能或自旋轨道耦合常数。未取得的正文/SI、原文化合物编号与精确光学温度继续列为待补证据。既有103条监督入口和旧模型未因本轮条件探索而自动重训。</p></section>'''
    js='''<script>(()=>{const search=document.getElementById('research-search'),prop=document.getElementById('research-property'),kind=document.getElementById('research-kind'),rows=[...document.querySelectorAll('#research-facts tbody tr')];function filter(){let count=0;const term=search.value.trim().toLowerCase();rows.forEach(r=>{r.hidden=!!((prop.value&&r.dataset.property!==prop.value)||(kind.value&&r.dataset.kind!==kind.value)||(term&&!r.textContent.toLowerCase().includes(term)));if(!r.hidden)count++});document.getElementById('research-count').textContent=`当前 ${count} / ${rows.length} 条事实；筛选不会补齐缺失或改变样本单位。`}search.addEventListener('input',filter);prop.addEventListener('change',filter);kind.addEventListener('change',filter);filter()})();</script>'''
    return matrix_html+series_html+followup_html+js,dict(matrix=summary,exploration=analysis)
