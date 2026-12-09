#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Four separate, grouped baseline regressions on the EXPANDED canonical set.

Input: reviewed_structure_properties_expanded.csv (185 obs / 71 structures;
mn-channel rows only for modeling — ligand/unresolved-channel rows excluded).
Same methodology as train_reviewed_baseline.py: grouped LOGO CV, no row-random
split, no target averaging, no global fitted preprocessing, no tuning on
held-out labels, no clipping, no reuse of historical predictions.


No row-random split, target averaging, global fitted preprocessing, tuning on
held-out labels, clipping, or reuse of historical model labels/predictions.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import platform

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from idem import atomic_write_text

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ROOT / '03_curated/collected/reviewed_structure_properties_expanded.csv'
FAMILIES = ROOT / '03_features/reviewed_material_families.csv'
SCREEN = ROOT / '05_deliverables/cif_screen'
OUT = ROOT / '04_models/canonical_baseline'
SEED = 20261101
N_BOOTSTRAP = 2000
PROPERTIES = ['emission_nm', 'plqy_pct', 'lifetime', 'fwhm_nm']
NAMES = {'emission_nm':'发射峰','plqy_pct':'PLQY','lifetime':'PL 寿命','fwhm_nm':'半峰宽'}
MODELS = ['training_mean', 'ridge', 'random_forest']
MODEL_NAMES = {'training_mean':'训练集均值','ridge':'岭回归 α=10','random_forest':'浅层随机森林'}
SENSITIVITY_EXCLUSIONS = {
    'M007971':'已明确为低温配体荧光，非 Mn 主发射',
    'M008197':'已明确为 STE 红带，非 Mn 主发射',
    'M008200':'变温系列的 Mn 绿带，未定位为单个测温点',
}
MN_FEATURES = ['mn_contact_mean','mn_contact_max','mn_halide_fraction',
               'mn_distance_mean_A','mn_distance_sd_A','mn_tau4_mean',
               'mn_angle_variance_mean','mn_asu_sites']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    atomic_write_text(str(path), json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def write_csv(path, rows):
    buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows);atomic_write_text(str(path),buf.getvalue())


def numeric(value):
    try:
        result=float(value)
        return result if np.isfinite(result) else np.nan
    except (ValueError,TypeError):
        return np.nan


def weighted_mean(values, weights):
    return float(np.average(values,weights=weights)) if len(values) else np.nan


def structure_weights(frame):
    counts=Counter(frame.structure_key)
    return np.array([1/counts[k] for k in frame.structure_key],dtype=float)


def component_groups(frame, include_family):
    """Transitive union: shared paper, structure identity or geometry cannot cross."""
    parent=list(range(len(frame)));seen={}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,row in enumerate(frame.to_dict('records')):
        keys=[('paper',row['paper_doi']),('structure',row['structure_id']),('geometry',row['structure_key'])]
        if include_family:keys.append(('family',row['family_id']))
        for key in keys:
            if key in seen:parent[find(i)]=find(seen[key])
            else:seen[key]=i
    members=defaultdict(list)
    for i in range(len(frame)):members[find(i)].append(str(frame.iloc[i].measurement_id))
    ids={root:'G-'+hashlib.sha256('|'.join(sorted(rows)).encode()).hexdigest()[:12] for root,rows in members.items()}
    return np.array([ids[find(i)] for i in range(len(frame))])


def prepare():
    measurements=pd.read_csv(TARGETS,keep_default_na=False,dtype=str)
    if measurements.measurement_id.nunique()!=len(measurements):
        raise ValueError('Duplicate observation IDs in canonical input.')
    if not ((measurements.sp_target_eligible=='1') & (measurements.sp_review_status=='verified_exact') & (measurements.dedup_role=='primary')).all():
        raise ValueError('Unreviewed, unlinked or duplicate rows cannot enter this baseline.')
    # canonical carries per-row emission_channel; only Mn-centered emission is a
    # valid modeling target (ligand fluorescence / unresolved non-optical rows
    # such as magnetic-relaxation lifetimes and MTT/Ru absorbance are excluded)
    dropped=measurements[measurements.emission_channel!='mn']
    if len(dropped):
        print('excluded non-mn-channel rows:',[(r.measurement_id,r.emission_channel) for r in dropped.itertuples()],flush=True)
    measurements=measurements[measurements.emission_channel=='mn'].reset_index(drop=True)
    if 'lifetime_regime' in measurements.columns:
        bad=measurements[measurements.lifetime_regime=='non_optical']
        if len(bad):
            print('excluded non_optical lifetime rows:',list(bad.measurement_id),flush=True)
        measurements=measurements[measurements.lifetime_regime!='non_optical'].reset_index(drop=True)
    registry={r['structure_id']:r for r in csv.DictReader((ROOT/'03_curated/collected/structures.csv').open())}
    families={r['structure_id']:r for r in csv.DictReader(FAMILIES.open())}
    features=[json.loads(line) for line in (SCREEN/'modeling_features.jsonl').read_text().splitlines()]
    by_path={p:r for r in features for p in r['source_paths']}
    raw=json.loads((SCREEN/'all_cifs.json').read_text())
    raw_by_key={r.get('geometry_key'):r for r in raw if r.get('geometry_key')}
    schema=json.loads((SCREEN/'feature_schema.json').read_text())
    num=[k for k in schema['numeric_features'] if k!='space_group_number']+schema['composition_features']+MN_FEATURES+['optical_temperature_K','excitation_nm']
    cats=['space_group_category','optical_temperature_status','sample_form']
    rows=[]
    for record in measurements.to_dict('records'):
        sid=record['structure_id'];r=by_path[registry[sid]['cif_path']];family=families[sid]
        values={k:numeric(r.get(k)) for k in num}
        sites=[s for s in raw_by_key[r['structure_key']]['metal_sites'] if s['element']=='Mn']
        occ=np.array([s['occupancy'] for s in sites],float)
        values['mn_asu_sites']=len(sites)
        if sites:
            values['mn_contact_mean']=weighted_mean([s['coordination_proxy'] for s in sites],occ)
            values['mn_contact_max']=max(s['coordination_proxy'] for s in sites)
            total=sum(s['coordination_proxy']*s['occupancy'] for s in sites)
            values['mn_halide_fraction']=sum(s['halide_neighbors']*s['occupancy'] for s in sites)/total if total else np.nan
            distances=[d for s in sites for d in s['bond_lengths_A']]
            distance_weights=[s['occupancy'] for s in sites for d in s['bond_lengths_A']]
            values['mn_distance_mean_A']=weighted_mean(distances,distance_weights)
            if distances:values['mn_distance_sd_A']=np.sqrt(weighted_mean((np.array(distances)-values['mn_distance_mean_A'])**2,distance_weights))
            for key,out in [('tau4','mn_tau4_mean'),('angle_variance_sum_over_5_deg2','mn_angle_variance_mean')]:
                valid=[s for s in sites if s.get(key) is not None]
                values[out]=weighted_mean([s[key] for s in valid],[s['occupancy'] for s in valid])
        temperature=numeric(record['temperature_value'])
        text=record.get('temperature_text','').lower()
        temperature_status='numeric' if np.isfinite(temperature) else 'room_unspecified' if 'room' in text else 'low_unspecified' if 'low_' in text else 'temperature_series' if 'series' in text else 'unknown'
        values.update(optical_temperature_K=temperature,excitation_nm=numeric(record['excitation_nm']),
                      space_group_category=str(r.get('space_group_number') or 'unknown'),optical_temperature_status=temperature_status,
                      sample_form={'single_crystal':'crystal','crystalline_solid':'solid_unspecified','solid':'solid_unspecified','polycrystalline':'powder'}.get(record['sample_state'],record['sample_state'] or 'unknown'))
        prop=record['property'];original_value=float(record['value_si'])
        value=100*original_value if prop=='plqy_pct' else np.log10(original_value) if prop=='lifetime' else original_value
        rows.append(dict(measurement_id=record['measurement_id'],structure_id=sid,structure_key=r['structure_key'],
                         property=prop,target=value,value_si=original_value,unit='log10(s)' if prop=='lifetime' else 'percentage_points' if prop=='plqy_pct' else 'nm',
                         paper_doi=record['sp_source_doi'].strip().lower(),family_id=family['family_id'],family_label=family['family_label'],
                         quality=r['quality'],source_file=record['source_file'],pdf_page=record['page'],
                         sensitivity_exclusion=SENSITIVITY_EXCLUSIONS.get(record['measurement_id'],''),**values))
    frame=pd.DataFrame(rows)
    frame['paper_group']=component_groups(frame,False)
    frame['family_group']=component_groups(frame,True)
    return frame,num,cats


def estimator(name, num, cats):
    if name=='training_mean':return DummyRegressor(strategy='mean')
    prep=ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),('scale',StandardScaler())]),num),
        ('categories',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats)])
    model=Ridge(alpha=10.) if name=='ridge' else RandomForestRegressor(n_estimators=200,max_depth=3,min_samples_leaf=2,max_features=.8,random_state=SEED,n_jobs=1)
    return Pipeline([('preprocess',prep),('nonconstant',VarianceThreshold()),('model',model)])


def fit_predict(name, train, test, num, cats):
    model=estimator(name,num,cats);w=structure_weights(train)
    if name=='training_mean':model.fit(np.zeros((len(train),1)),train.target,sample_weight=w);p=model.predict(np.zeros((len(test),1)))
    else:model.fit(train[num+cats],train.target,model__sample_weight=w);p=model.predict(test[num+cats])
    if not np.isfinite(p).all():raise ValueError('Nonfinite held-out prediction.')
    return model,p


def score(frame, truth, prediction):
    w=structure_weights(frame)
    return dict(mae=float(mean_absolute_error(truth,prediction,sample_weight=w)),
                rmse=float(np.sqrt(mean_squared_error(truth,prediction,sample_weight=w))),
                r2=float(r2_score(truth,prediction,sample_weight=w)))


def bootstrap(frame, truth, prediction, baseline, group_col):
    groups=frame[group_col].to_numpy();unique=np.unique(groups);w=structure_weights(frame)
    rng=np.random.default_rng(SEED);maes=[];gains=[]
    ae=np.abs(prediction-truth);be=np.abs(baseline-truth)
    for _ in range(N_BOOTSTRAP):
        sampled=Counter(rng.choice(unique,len(unique),replace=True));weights=w*np.array([sampled[g] for g in groups])
        maes.append(np.average(ae,weights=weights));gains.append(np.average(be-ae,weights=weights))
    return dict(mae_ci95=np.quantile(maes,[.025,.975]).tolist(),improvement_over_mean_ci95=np.quantile(gains,[.025,.975]).tolist())


def evaluate(frame, task, protocol, num, cats, predictions, splits):
    group_col='paper_group' if protocol=='paper' else 'family_group'
    frame=frame.reset_index(drop=True);groups=frame[group_col].to_numpy();out={name:np.full(len(frame),np.nan) for name in MODELS}
    for fold,(tr,te) in enumerate(LeaveOneGroupOut().split(frame,groups=groups),1):
        train,test=frame.iloc[tr],frame.iloc[te]
        overlap={key:sorted(set(train[key])&set(test[key])) for key in ['paper_doi','structure_id','structure_key','family_id']}
        if any(overlap[k] for k in ['paper_doi','structure_id','structure_key']) or (protocol=='family' and overlap['family_id']):
            raise ValueError('Group leakage detected: '+str(overlap))
        splits.append(dict(task=task,protocol=protocol,fold=fold,group=str(groups[te[0]]),n_train=len(tr),n_validation=len(te),
                           train_measurement_ids=';'.join(train.measurement_id),validation_measurement_ids=';'.join(test.measurement_id),
                           train_papers=';'.join(sorted(set(train.paper_doi))),validation_papers=';'.join(sorted(set(test.paper_doi))),
                           train_families=';'.join(sorted(set(train.family_id))),validation_families=';'.join(sorted(set(test.family_id))),
                           paper_overlap=len(overlap['paper_doi']),structure_overlap=len(overlap['structure_key']),family_overlap=len(overlap['family_id'])))
        for name in MODELS:
            _,p=fit_predict(name,train,test,num,cats);out[name][te]=p
            for j,(_,r) in enumerate(test.iterrows()):
                predictions.append(dict(task=task,property=r['property'],protocol=protocol,model=name,fold=fold,validation_group=str(groups[te[0]]),
                    measurement_id=r.measurement_id,structure_id=r.structure_id,structure_key=r.structure_key,paper_doi=r.paper_doi,family_id=r.family_id,
                    family_label=r.family_label,quality=r.quality,actual=float(r.target),predicted=float(p[j]),absolute_error=float(abs(p[j]-r.target)),
                    unit=r.unit,actual_si=float(r.value_si),predicted_si=float(10.**p[j]) if r['property']=='lifetime' else float(p[j]/100) if r['property']=='plqy_pct' else float(p[j]),
                    outside_training_target_range=bool(p[j]<train.target.min() or p[j]>train.target.max()),
                    physical_bound_violation=bool(r['property']=='plqy_pct' and (p[j]<0 or p[j]>100)),
                    optical_temperature_K=None if pd.isna(r.optical_temperature_K) else float(r.optical_temperature_K),
                    excitation_nm=None if pd.isna(r.excitation_nm) else float(r.excitation_nm),source_file=r.source_file,pdf_page=r.pdf_page))
    metrics=[];truth=frame.target.to_numpy()
    for name,p in out.items():
        if not np.isfinite(p).all():raise ValueError('OOF coverage incomplete.')
        metrics.append(dict(task=task,property=frame['property'].iloc[0],protocol=protocol,model=name,
            n_observations=len(frame),n_structures=frame.structure_key.nunique(),n_papers=frame.paper_doi.nunique(),
            n_families=frame.family_id.nunique(),n_validation_groups=len(set(groups)),unit=frame.unit.iloc[0],
            **score(frame,truth,p),**bootstrap(frame,truth,p,out['training_mean'],group_col),
            group_macro_mae=float(np.mean([np.mean(np.abs(p[groups==g]-truth[groups==g])) for g in np.unique(groups)])),
            plqy_out_of_bounds=int(sum((p<0)|(p>100))) if frame['property'].iloc[0]=='plqy_pct' else 0,
            median_error_factor=float(10.**np.median(np.abs(p-truth))) if frame['property'].iloc[0]=='lifetime' else None,
            error_factor_at_mae=float(10.**score(frame,truth,p)['mae']) if frame['property'].iloc[0]=='lifetime' else None,
            note='固定参数、按结构等权的留组预测；置信区间仅重采样OOF组，不包含重新拟合/模型选择不确定性。'))
    print(task,protocol,len(frame),'observations',len(set(groups)),'groups',[(m['model'],round(m['mae'],3),round(m['r2'],3)) for m in metrics],flush=True)
    return metrics


def figures(metrics, predictions):
    folder=OUT/'figures';folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Arial Unicode MS','font.size':10,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#fffdf8','axes.facecolor':'#fffdf8'})
    def save(name,fig):
        fig.tight_layout(pad=1.5);fig.savefig(folder/(name+'.svg'),metadata={'Date':None});plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for prop,ax in zip(PROPERTIES,axes.flat):
        mm=[m for m in metrics if m['task']==prop];x=np.arange(2)
        for i,name in enumerate(MODELS):
            rows=[next(m for m in mm if m['model']==name and m['protocol']==protocol) for protocol in ['paper','family']]
            yy=np.array([m['mae'] for m in rows]);ci=np.array([m['mae_ci95'] for m in rows])
            ax.bar(x+(i-1)*.23,yy,width=.22,color=['#a5a89d','#325f75','#b65330'][i],label=MODEL_NAMES[name])
            ax.errorbar(x+(i-1)*.23,yy,yerr=np.maximum(0,np.array([yy-ci[:,0],ci[:,1]-yy])),fmt='none',color='#485048',linewidth=.8,capsize=2)
        ax.set_xticks(x,['留论文','留材料家族 + 论文']);ax.set_title(NAMES[prop]);ax.set_ylabel('MAE / '+('log10(s)' if prop=='lifetime' else '百分点' if prop=='plqy_pct' else 'nm'));ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes.flat[0].legend(fontsize=8,frameon=False);save('baseline_mae',fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for prop,ax in zip(PROPERTIES,axes.flat):
        rows=[r for r in predictions if r['task']==prop and r['protocol']=='family' and r['model']=='ridge']
        xx=[r['actual'] for r in rows];yy=[r['predicted'] for r in rows];ax.scatter(xx,yy,s=28,c='#b65330',alpha=.8)
        low=min(xx);high=max(xx);ax.plot([low,high],[low,high],color='#64725f',linewidth=1)
        ax.set_title(NAMES[prop]+' · 留家族岭回归');unit='log10(s)' if prop=='lifetime' else '%' if prop=='plqy_pct' else 'nm'
        ax.set_xlabel('实测 / '+unit);ax.set_ylabel('留出预测 / '+unit);ax.grid(alpha=.2)
        annotated=set()
        for r in rows:
            if prop=='lifetime' and (r['actual_si']<1e-7 or r['absolute_error']>6) and r['structure_id'] not in annotated:
                offset=(6,14) if len(annotated)%2==0 else (6,-18)
                ax.annotate(r['structure_id'],(r['actual'],r['predicted']),fontsize=7,xytext=offset,
                            textcoords='offset points',arrowprops={'arrowstyle':'-','lw':.5,'color':'#64725f'})
                annotated.add(r['structure_id'])
    save('baseline_oof',fig)
    fig,ax=plt.subplots(figsize=(10,5))
    rows=[r for r in predictions if r['task']=='emission_nm' and r['protocol']=='family' and r['model']=='ridge'];by=defaultdict(list)
    for r in rows:by[r['family_label']].append(r['absolute_error'])
    ordered=sorted(by,key=lambda k:np.mean(by[k]));ax.barh([k+' · n='+str(len(by[k])) for k in ordered],[np.mean(by[k]) for k in ordered],color='#325f75');ax.set_xlabel('该家族留出发射峰 MAE / nm（观察行平均）');ax.grid(axis='x',alpha=.2);save('baseline_family_errors',fig)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frame,num,cats=prepare();metrics=[];predictions=[];splits=[]
    # Freeze configuration before fitting or seeing held-out scores.
    inputs=[TARGETS,FAMILIES,SCREEN/'modeling_features.jsonl',SCREEN/'all_cifs.json',SCREEN/'feature_schema.json',ROOT/'03_curated/collected/structures.csv',Path(__file__)]
    manifest=dict(input_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},seed=SEED,python=platform.python_version(),sklearn=sklearn.__version__,
        configuration=dict(training_mean='structure-balanced training mean',ridge={'alpha':10},random_forest={'n_estimators':200,'max_depth':3,'min_samples_leaf':2,'max_features':.8,'random_state':SEED}),
        numeric_features=num,categorical_features=cats,forbidden_features=['DOI','paper label','material family','phase text/color','monitoring/emission wavelength','other measured targets','historical predictions','PCA fit on the full data'],
        model_selection='None; parameters fixed in advance. All models reported; no best-model accuracy inferred from picking OOF scores.',
        split_definition='LeaveOneGroupOut: paper protocol unions paper + structure + geometry; family protocol unions these plus manually defined broad organic-scaffold/coordination-ligand family, transitively.',
        family_definition='71 structures in 15 target-independent manually curated broad chemistry families (49 reviewed + 22 canonical-expansion structures). A scoped grouping, not a complete chemical-similarity certificate.',
        preprocessing='Training-fold-only median imputation + missing indicators + scaling; train-only categorical one-hot and variance filtering. Unknown optical temperature is never replaced with diffraction temperature or assumed RT.',
        target_transforms={'emission_nm':'nm','plqy_pct':'fraction × 100; percentage points','lifetime':'log10(seconds)','fwhm_nm':'nm'},
        weighting='Each structure has total weight one within each task/training fold/evaluation. Multiple conditions remain separate, not averaged.',
        uncertainty='2000 paired group bootstrap resamples of fixed OOF predictions; descriptive interval excludes refitting/model-selection uncertainty.',
        clipping='None. Physical-bound violations and predictions outside training target range are exported.',
        validation_scope='Internal grouped cross-validation; no independent external experimental dataset.',sensitivity_exclusions=SENSITIVITY_EXCLUSIONS)
    for prop in PROPERTIES:
        subset=frame[frame.property==prop]
        for protocol in ['paper','family']:metrics.extend(evaluate(subset,prop,protocol,num,cats,predictions,splits))
    subset=frame[(frame.property=='emission_nm') & (frame.sensitivity_exclusion=='')]
    for protocol in ['paper','family']:metrics.extend(evaluate(subset,'emission_mn_candidate_sensitivity',protocol,num,cats,predictions,splits))
    figures(metrics,predictions)
    write_csv(OUT/'oof_predictions.csv',predictions);write_csv(OUT/'split_manifest.csv',splits)
    write_csv(OUT/'metrics.csv',[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v for k,v in m.items()} for m in metrics])
    frame.to_csv(OUT/'modeling_observations.csv',index=False)
    frame[['measurement_id','structure_id','structure_key','paper_doi','family_id','family_label','paper_group','family_group']].to_csv(OUT/'group_membership.csv',index=False)
    bundle={}
    for prop in PROPERTIES:
        subset=frame[frame.property==prop]
        for name in MODELS:
            model,_=fit_predict(name,subset,subset,num,cats);bundle[prop+'/'+name]=model
    joblib.dump(dict(models=bundle,numeric_features=num,categorical_features=cats,manifest=manifest),OUT/'baseline_models.joblib')
    results=dict(input_observations=len(frame),input_structures=frame.structure_key.nunique(),input_papers=frame.paper_doi.nunique(),input_families=frame.family_id.nunique(),
        metrics=metrics,splits=len(splits),oof_rows=len(predictions),leakage_check=dict(paper_overlap=0,geometry_overlap=0,family_overlap_in_family_protocol=0),
        source='expanded canonical set (mn-channel rows only)',experimental_values_unchanged=True,external_validation=False,
        quality_counts=dict(Counter(frame.quality)),manifest_path='04_models/reviewed_baseline/manifest.json')
    dump(OUT/'results.json',results)
    # Publish provenance last: an interrupted rerun must not bless older outputs.
    artifacts=['results.json','metrics.csv','oof_predictions.csv','split_manifest.csv',
               'group_membership.csv','modeling_observations.csv','baseline_models.joblib',
               'figures/baseline_mae.svg','figures/baseline_oof.svg','figures/baseline_family_errors.svg']
    manifest['output_sha256']={p:sha(OUT/p) for p in artifacts}
    dump(OUT/'manifest.json',manifest)
    print('Saved',OUT,flush=True)


if __name__=='__main__':
    main()
