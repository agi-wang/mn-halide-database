#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local-Mn grouped baselines on canonical channel-specific observations."""
from collections import Counter
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import LeaveOneGroupOut

import train_reviewed_baseline as base
from idem import sha256_file
from refine_optical_channels import OUT as REVIEW, historical_input_valid

ROOT=base.ROOT
OUT=ROOT/'04_models/channel_baseline'
NAMES={**base.MODEL_NAMES,'extra_trees':'浅层 ExtraTrees'}
NUM=base.MN_FEATURES+['optical_temperature_K','excitation_nm']
CATS=['optical_temperature_status','sample_form']
CONFIG=dict(seed=20261101,models=NAMES,features=NUM,categorical_features=CATS,
    ridge_alpha=10.,trees=dict(n_estimators=200,max_depth=3,min_samples_leaf=2,max_features=.8),
    training_quality=['A','B'],min_observations=6,min_structures=4,min_groups_per_protocol=3,
    tuning='none; configurations fixed before this channel-specific run',
    lifetime='log10(s); reported ns/fs-excitation and us/ms regimes modeled as separate tasks',
    conditions='original explicit fields only; train-only median/missing indicators/scaling/encoding',
    weight='each structure total weight one within each task; no target averaging or clipping')


def make_model(name):
    if name!='extra_trees':return base.estimator(name,NUM,CATS)
    model=base.estimator('ridge',NUM,CATS)
    model.set_params(model=ExtraTreesRegressor(**CONFIG['trees'],random_state=base.SEED,n_jobs=1))
    return model


def fit_predict(name,train,test):
    model=make_model(name);w=base.structure_weights(train)
    if name=='training_mean':
        model.fit(np.zeros((len(train),1)),train.target,sample_weight=w)
        pred=model.predict(np.zeros((len(test),1)))
    else:
        model.fit(train[NUM+CATS],train.target,model__sample_weight=w);pred=model.predict(test[NUM+CATS])
    return model,np.asarray(pred,dtype=float)


def main():
    OUT.mkdir(exist_ok=True)
    inputs=[base.TARGETS,base.FAMILIES,REVIEW/'manifest.json',REVIEW/'decisions.json',
        ROOT/'04_models/reviewed_baseline/modeling_observations.csv',
        ROOT/'03_features/crystal_ml/calculation_admission.csv',ROOT/'scripts/train_reviewed_baseline.py',Path(__file__)]
    hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in inputs}
    registry=pd.read_csv(ROOT/'03_curated/collected/structures.csv',dtype=str).set_index('structure_id')
    original_manifest=json.loads((ROOT/'04_models/reviewed_baseline/manifest.json').read_text())
    if not all(historical_input_valid(p,h) for p,h in original_manifest['input_sha256'].items()):
        raise ValueError('Original descriptor cache input/snapshot identity mismatch')
    old=pd.read_csv(ROOT/'04_models/reviewed_baseline/modeling_observations.csv',dtype={'structure_id':str,'space_group_category':str}).set_index('measurement_id')
    sources=pd.read_csv(base.TARGETS,keep_default_na=False,dtype=str)
    quality=pd.read_csv(ROOT/'03_features/crystal_ml/calculation_admission.csv').set_index('graph_id').quality_tier.to_dict()
    rows=[]
    for r in sources.to_dict('records'):
        f=old.loc[r['measurement_id']].to_dict()
        if f['structure_id']!=r['structure_id'] or not np.isclose(f['value_si'],float(r['value_si']),rtol=1e-12,atol=0):
            raise ValueError('Canonical observation no longer matches the cached structure/value')
        path=ROOT/registry.loc[r['structure_id'],'cif_path'];hashes[str(path.relative_to(ROOT))]=sha256_file(path)
        temp=base.numeric(r['temperature_value']);text=r['temperature_text'].lower()
        temp_status='numeric' if np.isfinite(temp) else 'room_unspecified' if 'room' in text else 'low_unspecified' if 'low_' in text else 'temperature_series' if 'series' in text else 'unknown'
        channel=r['emission_channel'];regime=r['lifetime_regime']
        task=channel+'__'+r['property']+('__'+regime if r['property']=='lifetime' else '')
        tier=quality[f['structure_key']]
        reasons=[]
        if tier not in {'A','B'}:reasons.append('structure_quality_'+tier)
        if r['condition_scope']=='unlocalized_temperature_series':reasons.append('unlocalized_temperature_series')
        if channel in {'mixed','unresolved'}:reasons.append('not_channel_resolved')
        f.update(measurement_id=r['measurement_id'],task=task,emission_channel=channel,lifetime_regime=regime,
            channel_assignment_status=r['channel_assignment_status'],graph_quality=tier,
            optical_temperature_K=temp,excitation_nm=base.numeric(r['excitation_nm']),optical_temperature_status=temp_status,
            sample_form={'single_crystal':'crystal','crystalline_solid':'solid_unspecified','solid':'solid_unspecified','polycrystalline':'powder'}.get(r['sample_state'],r['sample_state'] or 'unknown'),
            condition_scope=r['condition_scope'],source_measurement_ids_json=r['source_measurement_ids_json'],
            eligible=not reasons,exclusion_reason=';'.join(reasons),channel_evidence_json=r['channel_evidence_json'])
        rows.append(f)
    frame=pd.DataFrame(rows);frame['paper_group']=base.component_groups(frame,False);frame['family_group']=base.component_groups(frame,True)
    frame.to_csv(OUT/'observations.csv',index=False)
    frame[['measurement_id','structure_id','structure_key','paper_doi','family_id','family_label','paper_group','family_group']].to_csv(OUT/'group_membership.csv',index=False)
    base.dump(OUT/'configuration.json',CONFIG)
    predictions=[];splits=[];metrics=[];status=[];models={};foldmodels={}
    for task,allrows in frame.groupby('task',sort=True):
        data=allrows[allrows.eligible].reset_index(drop=True)
        counts=dict(task=task,emission_channel=allrows.emission_channel.iloc[0],property=allrows.property.iloc[0],
            n_canonical=len(allrows),n_eligible=len(data),n_structures=data.structure_key.nunique(),
            paper_groups=data.paper_group.nunique(),family_groups=data.family_group.nunique())
        ready=len(data)>=6 and data.structure_key.nunique()>=4 and min(data.paper_group.nunique(),data.family_group.nunique())>=3
        counts['status']='modeled' if ready else 'insufficient_independent_samples';status.append(counts)
        if not ready:continue
        for protocol in ['paper','family']:
            group='paper_group' if protocol=='paper' else 'family_group'
            out={name:np.full(len(data),np.nan) for name in NAMES}
            for fold,(tr,te) in enumerate(LeaveOneGroupOut().split(data,groups=data[group]),1):
                train,test=data.iloc[tr],data.iloc[te]
                for col in ['paper_doi','structure_id','structure_key']+(['family_id'] if protocol=='family' else []):
                    if set(train[col])&set(test[col]):raise ValueError('Group leakage')
                splits.append(dict(task=task,protocol=protocol,fold=fold,group=data.iloc[te[0]][group],
                    train_measurement_ids=';'.join(train.measurement_id),validation_measurement_ids=';'.join(test.measurement_id),
                    n_train=len(train),n_validation=len(test)))
                for name in NAMES:
                    model,p=fit_predict(name,train,test);out[name][te]=p
                    foldmodels[(task,protocol,fold,name)]=dict(model=model,train_ids=train.measurement_id.tolist(),validation_ids=test.measurement_id.tolist())
                    for j,r in enumerate(test.to_dict('records')):
                        predictions.append(dict(task=task,property=r['property'],emission_channel=r['emission_channel'],protocol=protocol,model=name,fold=fold,
                            validation_group=r[group],measurement_id=r['measurement_id'],structure_id=r['structure_id'],structure_key=r['structure_key'],paper_doi=r['paper_doi'],family_id=r['family_id'],
                            actual=float(r['target']),predicted=float(p[j]),absolute_error=abs(float(p[j])-r['target']),unit=r['unit'],
                            physical_bound_violation=bool(r['property']=='plqy_pct' and not 0<=p[j]<=100),
                            source_file=r['source_file'],pdf_page=r['pdf_page']))
            for name,p in out.items():
                metrics.append(dict(task=task,property=data.property.iloc[0],emission_channel=data.emission_channel.iloc[0],protocol=protocol,model=name,
                    n_observations=len(data),n_structures=data.structure_key.nunique(),n_papers=data.paper_doi.nunique(),n_families=data.family_id.nunique(),n_validation_groups=data[group].nunique(),
                    unit=data.unit.iloc[0],**base.score(data,data.target,p),**base.bootstrap(data,data.target.to_numpy(),p,out['training_mean'],group),
                    physical_bound_violations=int(sum((p<0)|(p>100))) if data.property.iloc[0]=='plqy_pct' else 0))
            print(task,protocol,[(name,round(base.score(data,data.target,p)['mae'],3)) for name,p in out.items()],flush=True)
        for name in NAMES:models[(task,name)]=fit_predict(name,data,data)[0]
    pd.DataFrame(predictions).to_csv(OUT/'oof_predictions.csv',index=False)
    pd.DataFrame(splits).to_csv(OUT/'split_manifest.csv',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(status).to_csv(OUT/'task_status.csv',index=False)
    joblib.dump(models,OUT/'fitted_models.joblib',compress=3);joblib.dump(foldmodels,OUT/'fold_models.joblib',compress=3)
    result=dict(canonical_observations=len(frame),source_statements=int(frame.source_measurement_ids_json.map(lambda x:len(json.loads(x))).sum()),
        structures=frame.structure_key.nunique(),quality_counts=frame.graph_quality.value_counts().to_dict(),
        eligible_observations=int(frame.eligible.sum()),task_status=status,metrics=metrics,model_names=NAMES,
        modeled_tasks=len(models)//len(NAMES),splits=len(splits),oof_predictions=len(predictions),saved_fold_models=len(foldmodels),
        configuration=CONFIG,external_validation=False,model_selection='All fixed models reported; no outer-label tuning',
        limits=['Channel labels follow author assignments, not independent proof of mechanism.',
            'PLQY is the material yield for a dominant-emission class, not inferred band-resolved quantum yield.',
            'Missing conditions remain missing; preprocessing imputation is train-only and is not a new measured condition.',
            'Grouped internal CV, one seed; no reliable external precision or calibrated per-candidate interval yet.',
            'Comparison to old mixed-channel 84-row scores changes task/data and cannot isolate an algorithm improvement.'])
    base.dump(OUT/'results.json',result)
    base.dump(OUT/'manifest.json',dict(input_sha256=hashes,configuration=CONFIG,
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=base.sklearn.__version__),
        output_sha256={str(p.relative_to(OUT)):sha256_file(p) for p in OUT.iterdir() if p.is_file() and p.name not in {'manifest.json','validation.json','browser_validation.json'}}))
    print('Completed channel baselines',len(metrics),'metrics,',len(foldmodels),'saved fold models',flush=True)


if __name__=='__main__':main()
