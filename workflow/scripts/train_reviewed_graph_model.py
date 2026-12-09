#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A/B-only structural pretraining and matched, grouped optical regressions.

Run with the workspace Python (NumPy/pandas/sklearn/PyTorch are installed).
No outer-validation tuning, pseudo labels, condition averaging or random row CV.
"""
from __future__ import annotations

from collections import Counter
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import LeaveOneGroupOut

import train_reviewed_baseline as base
from crystal_dataset import iter_graphs
from idem import atomic_write_bytes, atomic_write_text, sha256_file

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'03_features/crystal_ml'
OUT=ROOT/'04_models/reviewed_graph_model'
SEED=20261102
CONFIG=dict(seed=SEED,device='cpu',cpu_threads=2,hidden=32,layers=2,radial_basis=16,
    cutoff_A=5.,mask_fraction=.15,pretrain_epochs=8,pretrain_lr=.002,pretrain_weight_decay=.0001,
    batch_nodes=4096,batch_edges=180000,head_steps=80,head_lr=.01,
    finetune_epochs=40,encoder_lr=.001,head_lr_finetune=.002,weight_decay=.001,
    gradient_clip=5.,seeds=[SEED],outer_validation_tuning=False,
    condition_filter='remove training-invariant transformed columns, including all-missing numeric inputs; empty condition vector allowed',
    pretraining_checkpoint='lowest background self-supervised validation loss; never optical validation labels',
    paper_pretraining='A/B background train partition, excluding every reviewed-label connected component',
    family_pretraining='same exclusions plus carbon-free background: all supervised structures have carbon-containing organic families',
    symmetry_compression='one representative per ASU site; full-cell multiplicity-weighted pooling; all representative periodic radius edges retained')
MODEL_NAMES={**base.MODEL_NAMES,'gnn_random':'同架构随机初始化 GNN','gnn_pretrained':'结构预训练后微调 GNN'}


def dump(path,value):
    atomic_write_text(str(path),json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def save_torch(path,value):
    buf=io.BytesIO();torch.save(value,buf);atomic_write_bytes(str(path),buf.getvalue())


def seed(value):
    random.seed(value);np.random.seed(value);torch.manual_seed(value)


def compress_graph(g):
    """Symmetry quotient for this distance-only invariant message-passing model.

    Full graphs stay unchanged on disk. A representative's complete incoming
    periodic neighbor list determines every symmetry-equivalent node update.
    """
    _,first,inverse,mult=np.unique(g['asu_index'],return_index=True,return_inverse=True,return_counts=True)
    keep=np.zeros(len(g['z']),dtype=bool);keep[first]=True
    selected=keep[g['edge_index'][0]]
    return arrays_to_graph(g['z'][first],inverse[g['edge_index'][:,selected]],
                           g['edge_distance'][selected],mult)


def arrays_to_graph(z,edges,distance,mult):
    d=torch.as_tensor(distance.copy(),dtype=torch.float32)
    centers=torch.linspace(0,5,CONFIG['radial_basis'])
    return dict(z=torch.as_tensor(z.copy(),dtype=torch.long),edge=torch.as_tensor(edges.copy(),dtype=torch.long),
        rbf=torch.exp(-((d[:,None]-centers[None,:])/.4)**2),
        mult=torch.as_tensor(mult.copy(),dtype=torch.float32))


def pack(keys,graphs):
    zz=[];ee=[];rr=[];mm=[];bb=[];offset=0
    for idx,key in enumerate(keys):
        g=graphs[key];zz.append(g['z']);ee.append(g['edge']+offset);rr.append(g['rbf']);mm.append(g['mult'])
        bb.append(torch.full((len(g['z']),),idx,dtype=torch.long));offset+=len(g['z'])
    return dict(z=torch.cat(zz),edge=torch.cat(ee,dim=1),rbf=torch.cat(rr),mult=torch.cat(mm),batch=torch.cat(bb),n_graphs=len(keys))


def batches(keys,graphs):
    batch=[];nodes=edges=0
    for key in keys:
        g=graphs[key];n=len(g['z']);e=g['edge'].shape[1]
        if batch and (nodes+n>CONFIG['batch_nodes'] or edges+e>CONFIG['batch_edges']):
            yield batch;batch=[];nodes=edges=0
        batch.append(key);nodes+=n;edges+=e
    if batch:yield batch


class Encoder(nn.Module):
    def __init__(self):
        super().__init__();h=CONFIG['hidden']
        self.embedding=nn.Embedding(119,h)
        self.filters=nn.ModuleList([nn.Linear(CONFIG['radial_basis'],1) for _ in range(CONFIG['layers'])])
        self.self_layers=nn.ModuleList([nn.Linear(h,h) for _ in range(CONFIG['layers'])])
        self.neighbor_layers=nn.ModuleList([nn.Linear(h,h) for _ in range(CONFIG['layers'])])
        self.norms=nn.ModuleList([nn.LayerNorm(h) for _ in range(CONFIG['layers'])])

    def nodes(self,g,z=None):
        h=self.embedding(g['z'] if z is None else z);i,j=g['edge']
        degree=torch.bincount(i,minlength=len(h)).clamp_min(1).to(h.dtype)[:,None]
        for filt,own,neighbor,norm in zip(self.filters,self.self_layers,self.neighbor_layers,self.norms):
            weight=torch.sigmoid(filt(g['rbf']))
            aggregate=torch.zeros_like(h).index_add_(0,i,h[j]*weight)/degree
            h=norm(h+torch.nn.functional.silu(own(h)+neighbor(aggregate)))
        return h

    def forward(self,g):
        h=self.nodes(g);idx=g['batch'];w=g['mult'][:,None]
        totals=torch.zeros(g['n_graphs'],1).index_add_(0,idx,w).clamp_min(1)
        pooled=torch.zeros(g['n_graphs'],h.shape[1]).index_add_(0,idx,h*w)/totals
        mnw=w*(g['z']==25)[:,None]
        mncounts=torch.zeros(g['n_graphs'],1).index_add_(0,idx,mnw).clamp_min(1)
        mn=torch.zeros_like(pooled).index_add_(0,idx,h*mnw)/mncounts
        return torch.cat([pooled,mn],dim=1)


def pretext(encoder,classifier,g,generator):
    mask=torch.rand(len(g['z']),generator=generator)<CONFIG['mask_fraction']
    # Every graph contributes, including one-site crystals.
    for k in range(g['n_graphs']):
        ids=torch.nonzero(g['batch']==k).flatten()
        if not mask[ids].any():mask[ids[torch.randint(len(ids),(1,),generator=generator)]]=True
    z=g['z'].clone();z[mask]=0
    logits=classifier(encoder.nodes(g,z)[mask]);target=g['z'][mask]
    loss=torch.nn.functional.cross_entropy(logits,target,reduction='none')
    weights=g['mult'][mask];idx=g['batch'][mask]
    denom=torch.zeros(g['n_graphs']).index_add_(0,idx,weights).clamp_min(1)
    graph_loss=torch.zeros(g['n_graphs']).index_add_(0,idx,loss*weights)/denom
    correct=torch.zeros(g['n_graphs']).index_add_(0,idx,(logits.argmax(1)==target).float()*weights)/denom
    return graph_loss.mean(),float(correct.mean().detach()),int(mask.sum())


def pretrain(protocol,train_keys,val_keys,graphs,fingerprint):
    checkpoint=OUT/f'pretraining_{protocol}.pt';info_path=OUT/f'pretraining_{protocol}.json'
    if checkpoint.exists() and info_path.exists():
        info=json.loads(info_path.read_text())
        if info.get('fingerprint')==fingerprint and sha256_file(checkpoint)==info.get('checkpoint_sha256'):
            print('Reuse complete pretraining',protocol,flush=True)
            return torch.load(checkpoint,weights_only=True)['encoder'],info
    seed(SEED);encoder=Encoder();classifier=nn.Linear(CONFIG['hidden'],119)
    opt=torch.optim.AdamW(list(encoder.parameters())+list(classifier.parameters()),lr=CONFIG['pretrain_lr'],weight_decay=CONFIG['pretrain_weight_decay'])
    curves=[];best_loss=float('inf');best_state=None;best_classifier=None;best_epoch=None
    for epoch in range(CONFIG['pretrain_epochs']+1):
        start=time.monotonic()
        if epoch:
            encoder.train();classifier.train();order=np.random.default_rng(SEED+epoch).permutation(train_keys).tolist()
            total_loss=total_acc=total_n=masked=0
            generator=torch.Generator().manual_seed(SEED+epoch)
            for keys in batches(order,graphs):
                g=pack(keys,graphs);opt.zero_grad();loss,acc,m=pretext(encoder,classifier,g,generator)
                loss.backward();nn.utils.clip_grad_norm_(list(encoder.parameters())+list(classifier.parameters()),CONFIG['gradient_clip']);opt.step()
                total_loss+=float(loss.detach())*len(keys);total_acc+=acc*len(keys);total_n+=len(keys);masked+=m
            train_loss=total_loss/total_n;train_accuracy=total_acc/total_n
        else:train_loss=train_accuracy=None;masked=0
        encoder.eval();classifier.eval();val_loss=val_accuracy=n=0
        with torch.no_grad():
            generator=torch.Generator().manual_seed(SEED+987)
            for keys in batches(sorted(val_keys),graphs):
                loss,acc,_=pretext(encoder,classifier,pack(keys,graphs),generator)
                val_loss+=float(loss)*len(keys);val_accuracy+=acc*len(keys);n+=len(keys)
        val_loss/=n;val_accuracy/=n
        row=dict(protocol=protocol,epoch=epoch,train_graphs=len(train_keys),validation_graphs=len(val_keys),
            train_masked_atom_loss=train_loss,train_masked_atom_accuracy=train_accuracy,
            validation_masked_atom_loss=val_loss,validation_masked_atom_accuracy=val_accuracy,
            training_masked_asu_sites=masked,seconds=time.monotonic()-start)
        curves.append(row);base.write_csv(OUT/f'pretraining_{protocol}_curves.csv',curves)
        print('Pretrain',protocol,'epoch',epoch,'val loss',round(val_loss,4),'val acc',round(val_accuracy,4),'seconds',round(row['seconds'],1),flush=True)
        if epoch and val_loss<best_loss:
            best_loss=val_loss;best_state=copy.deepcopy(encoder.state_dict());best_classifier=copy.deepcopy(classifier.state_dict());best_epoch=epoch
    save_torch(checkpoint,dict(encoder=best_state,classifier=best_classifier,configuration=CONFIG))
    info=dict(fingerprint=fingerprint,train_graphs=len(train_keys),validation_graphs=len(val_keys),
        selected_epoch=best_epoch,best_self_supervised_validation_loss=best_loss,curves=curves,
        checkpoint_sha256=sha256_file(checkpoint),uses_optical_labels=False)
    dump(info_path,info);return best_state,info


def fit_gnn(train,test,graphs,initial_state,fold_seed):
    seed(fold_seed);encoder=Encoder()
    if initial_state is not None:encoder.load_state_dict(initial_state)
    num=['optical_temperature_K','excitation_nm'];cats=['optical_temperature_status','sample_form']
    prep=base.estimator('ridge',num,cats)['preprocess']
    train_context=prep.fit_transform(train[num+cats]);test_context=prep.transform(test[num+cats])
    keep=np.var(train_context,axis=0)>0
    ctx=torch.as_tensor(train_context[:,keep],dtype=torch.float32)
    test_ctx=torch.as_tensor(test_context[:,keep],dtype=torch.float32)
    condition_preprocessor=dict(transformer=prep,nonconstant_mask=keep)
    keys=sorted(set(train.structure_key));keyidx={k:i for i,k in enumerate(keys)}
    lookup=torch.tensor([keyidx[k] for k in train.structure_key]);g=pack(keys,graphs)
    test_keys=sorted(set(test.structure_key));testidx={k:i for i,k in enumerate(test_keys)}
    test_lookup=torch.tensor([testidx[k] for k in test.structure_key]);tg=pack(test_keys,graphs)
    weights=torch.as_tensor(base.structure_weights(train),dtype=torch.float32);weights/=weights.sum()
    truth=torch.tensor(train.target.to_numpy(),dtype=torch.float32)
    center=(truth*weights).sum();scale=torch.sqrt(((truth-center)**2*weights).sum()).clamp_min(1e-6);y=(truth-center)/scale
    head=nn.Sequential(nn.Linear(2*CONFIG['hidden']+ctx.shape[1],16),nn.SiLU(),nn.Linear(16,1))
    headopt=torch.optim.AdamW(head.parameters(),lr=CONFIG['head_lr'],weight_decay=CONFIG['weight_decay'])
    encoder.eval()
    with torch.no_grad():emb=encoder(g)[lookup]
    for _ in range(CONFIG['head_steps']):
        headopt.zero_grad();pred=head(torch.cat([emb,ctx],dim=1)).flatten();loss=((pred-y)**2*weights).sum();loss.backward();headopt.step()
    opt=torch.optim.AdamW([dict(params=encoder.parameters(),lr=CONFIG['encoder_lr']),dict(params=head.parameters(),lr=CONFIG['head_lr_finetune'])],weight_decay=CONFIG['weight_decay'])
    encoder.train();head.train()
    for _ in range(CONFIG['finetune_epochs']):
        opt.zero_grad();pred=head(torch.cat([encoder(g)[lookup],ctx],dim=1)).flatten()
        loss=((pred-y)**2*weights).sum();loss.backward();nn.utils.clip_grad_norm_(list(encoder.parameters())+list(head.parameters()),CONFIG['gradient_clip']);opt.step()
    encoder.eval();head.eval()
    with torch.no_grad():prediction=(head(torch.cat([encoder(tg)[test_lookup],test_ctx],dim=1)).flatten()*scale+center).numpy()
    if not np.isfinite(prediction).all():raise ValueError('Nonfinite graph prediction')
    saved=dict(encoder=encoder.state_dict(),head=head.state_dict(),condition_dimension=int(ctx.shape[1]),
               target_center=float(center),target_scale=float(scale),seed=fold_seed,configuration=CONFIG,
               train_ids=train.measurement_id.tolist(),validation_ids=test.measurement_id.tolist())
    return prediction,saved,condition_preprocessor


def paired_gain(frame,truth,prediction,reference,group_col):
    rng=np.random.default_rng(SEED);groups=frame[group_col].to_numpy();unique=np.unique(groups);weights=base.structure_weights(frame)
    change=abs(reference-truth)-abs(prediction-truth);gains=[]
    for _ in range(2000):
        counts=Counter(rng.choice(unique,len(unique),replace=True));w=weights*np.array([counts[g] for g in groups]);gains.append(np.average(change,weights=w))
    return np.quantile(gains,[.025,.975]).tolist()


def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(CONFIG['cpu_threads']);torch.use_deterministic_algorithms(True)
    inputs=[DATA/'manifest.json',DATA/'structures.csv',DATA/'observations.csv',
            ROOT/'scripts/train_reviewed_baseline.py',ROOT/'scripts/crystal_dataset.py',Path(__file__)]
    input_hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in inputs}
    dataset_manifest=json.loads((DATA/'manifest.json').read_text())
    if not all(sha256_file(ROOT/p)==h for p,h in dataset_manifest['input_sha256'].items()):raise ValueError('Dataset source inputs changed; rebuild dataset first')
    if not all(sha256_file(DATA/p)==h for p,h in dataset_manifest['output_sha256'].items()):raise ValueError('Dataset outputs changed')
    input_hashes.update(dataset_manifest['input_sha256'])
    for p in [base.TARGETS,base.FAMILIES,base.SCREEN/'all_cifs.json',base.SCREEN/'modeling_features.jsonl',base.SCREEN/'feature_schema.json',ROOT/'03_curated/collected/structures.csv']:
        input_hashes[str(p.relative_to(ROOT))]=sha256_file(p)
    versions=dict(torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=base.sklearn.__version__)
    fingerprint=hashlib.sha256(json.dumps([input_hashes,CONFIG,versions],sort_keys=True).encode()).hexdigest()
    if (OUT/'manifest.json').exists():
        old=json.loads((OUT/'manifest.json').read_text())
        if old['fingerprint']==fingerprint and all(sha256_file(OUT/p)==h for p,h in old['output_sha256'].items()):
            print('Unchanged experiment; skip',flush=True);return
    dump(OUT/'configuration.json',dict(configuration=CONFIG,input_sha256=input_hashes,fingerprint=fingerprint,
        versions=versions,model_names=MODEL_NAMES,model_selection='All fixed models reported; no outer-label tuning'))
    records=read_csv(DATA/'structures.csv');obs=read_csv(DATA/'observations.csv');ab=[r for r in records if r['quality_tier'] in {'A','B'}]
    allowed={r['measurement_id'] for r in obs if r['quality_tier'] in {'A','B'}}
    frame,num,cats=base.prepare();frame=frame[frame.measurement_id.isin(allowed)].reset_index(drop=True)
    if len(frame)!=84 or frame.structure_key.nunique()!=39:raise ValueError('Expected 84 A/B observations on 39 structures')
    row_by_key={r['graph_id']:r for r in records};labeled_keys=set(frame.structure_key)
    if any('C' not in row_by_key[k]['elements'].split(';') for k in labeled_keys):raise ValueError('Carbon-free family guard must be reviewed')
    forbidden_groups={r['split_group'] for r in records if r['has_reviewed_targets']=='1'}
    membership=[];pools={p:{s:[] for s in ['train','validation']} for p in ['paper','family']}
    for r in ab:
        background=r['split_group'] not in forbidden_groups;carbon_free='C' not in r['elements'].split(';')
        eligible_paper=background and r['default_split'] in {'train','validation'}
        eligible_family=eligible_paper and carbon_free
        membership.append(dict(graph_id=r['graph_id'],quality_tier=r['quality_tier'],source_dois=r['source_dois'],source_ids=r['source_ids'],
            known_family_ids=r['known_family_ids'],split_group=r['split_group'],default_split=r['default_split'],
            excluded_supervised_related_component=int(not background),carbon_free=int(carbon_free),
            used_paper_pretrain=int(eligible_paper),used_family_pretrain=int(eligible_family)))
        if eligible_paper:pools['paper'][r['default_split']].append(r['graph_id'])
        if eligible_family:pools['family'][r['default_split']].append(r['graph_id'])
    base.write_csv(OUT/'pretraining_membership.csv',membership)
    frame.to_csv(OUT/'observations_84.csv',index=False)
    graphs={};symmetry=[];seed(SEED);probe=Encoder().eval()
    print('Loading and symmetry-compressing A/B graphs',len(ab),flush=True)
    for meta,g in iter_graphs(DATA,tiers=('A','B')):
        key=meta['graph_id'];graphs[key]=compress_graph(g)
        if key in labeled_keys:
            full=arrays_to_graph(g['z'],g['edge_index'],g['edge_distance'],np.ones(len(g['z']),dtype=int))
            with torch.no_grad():
                full_out=probe(pack([key],{key:full}));small_out=probe(pack([key],graphs))
            error=float((full_out-small_out).abs().max())
            if error>2e-4:raise ValueError('Symmetry compression changes model representation: '+key)
            symmetry.append(dict(graph_id=key,full_nodes=len(g['z']),quotient_nodes=len(graphs[key]['z']),
                full_edges=g['edge_index'].shape[1],quotient_edges=graphs[key]['edge'].shape[1],max_forward_difference=error))
    base.write_csv(OUT/'symmetry_forward_audit.csv',symmetry)
    print('Loaded; pools',pools.keys(),{p:{s:len(v) for s,v in pp.items()} for p,pp in pools.items()},flush=True)
    pretrained={};pretraining_infos={}
    for protocol in ['paper','family']:
        pretrained[protocol],pretraining_infos[protocol]=pretrain(protocol,pools[protocol]['train'],pools[protocol]['validation'],graphs,fingerprint)
    predictions=[];splits=[];metrics=[]
    for prop in base.PROPERTIES:
        data=frame[frame.property==prop].reset_index(drop=True)
        for protocol in ['paper','family']:
            # Re-run the original 3 baselines on exactly the same 84-row subset.
            base.evaluate(data,prop,protocol,num,cats,predictions,splits)
            group_col='paper_group' if protocol=='paper' else 'family_group'
            groups=data[group_col].to_numpy()
            for fold,(tr,te) in enumerate(LeaveOneGroupOut().split(data,groups=groups),1):
                train,test=data.iloc[tr],data.iloc[te]
                for name,state in [('gnn_random',None),('gnn_pretrained',pretrained[protocol])]:
                    p,checkpoint,prep=fit_gnn(train,test,graphs,state,SEED+fold)
                    path=OUT/'fold_models'/prop/protocol/f'{fold:02d}_{name}.pt';save_torch(path,checkpoint)
                    path.parent.mkdir(parents=True,exist_ok=True);joblib.dump(prep,path.with_suffix('.joblib'))
                    for j,r in enumerate(test.to_dict('records')):
                        value=float(p[j]);predictions.append(dict(task=prop,property=prop,protocol=protocol,model=name,fold=fold,
                            validation_group=str(groups[te[0]]),measurement_id=r['measurement_id'],structure_id=r['structure_id'],
                            structure_key=r['structure_key'],paper_doi=r['paper_doi'],family_id=r['family_id'],family_label=r['family_label'],
                            quality=r['quality'],actual=float(r['target']),predicted=value,absolute_error=abs(value-r['target']),unit=r['unit'],
                            actual_si=float(r['value_si']),predicted_si=float(10.**value) if prop=='lifetime' else value/100 if prop=='plqy_pct' else value,
                            outside_training_target_range=bool(value<train.target.min() or value>train.target.max()),
                            physical_bound_violation=bool((prop=='plqy_pct' and not 0<=value<=100) or (prop in {'emission_nm','fwhm_nm'} and value<=0)),
                            optical_temperature_K=None if pd.isna(r['optical_temperature_K']) else float(r['optical_temperature_K']),
                            excitation_nm=None if pd.isna(r['excitation_nm']) else float(r['excitation_nm']),source_file=r['source_file'],pdf_page=r['pdf_page']))
                print('Graph CV',prop,protocol,fold,'/',len(np.unique(groups)),flush=True)
            pp=pd.DataFrame([r for r in predictions if r['task']==prop and r['protocol']==protocol])
            aligned={name:pp[pp.model==name].set_index('measurement_id').loc[data.measurement_id,'predicted'].to_numpy() for name in MODEL_NAMES}
            truth=data.target.to_numpy()
            for name,p in aligned.items():
                metrics.append(dict(task=prop,property=prop,protocol=protocol,model=name,n_observations=len(data),n_structures=data.structure_key.nunique(),
                    n_papers=data.paper_doi.nunique(),n_families=data.family_id.nunique(),n_validation_groups=len(np.unique(groups)),unit=data.unit.iloc[0],
                    **base.score(data,truth,p),**base.bootstrap(data,truth,p,aligned['training_mean'],group_col),
                    improvement_over_ridge_ci95=paired_gain(data,truth,p,aligned['ridge'],group_col),
                    improvement_over_random_gnn_ci95=paired_gain(data,truth,p,aligned['gnn_random'],group_col),
                    plqy_out_of_bounds=int(((p<0)|(p>100)).sum()) if prop=='plqy_pct' else 0,
                    nonpositive_wavelength_width_predictions=int((p<=0).sum()) if prop in {'emission_nm','fwhm_nm'} else 0))
            base.write_csv(OUT/'oof_predictions.csv',predictions);dump(OUT/'partial_metrics.json',metrics)
            print('Completed',prop,protocol,[(m['model'],round(m['mae'],3)) for m in metrics if m['task']==prop and m['protocol']==protocol],flush=True)
    base.write_csv(OUT/'splits.csv',splits)
    base.write_csv(OUT/'metrics.csv',[{k:json.dumps(v) if isinstance(v,list) else v for k,v in m.items()} for m in metrics])
    result=dict(observations=len(frame),structures=frame.structure_key.nunique(),papers=frame.paper_doi.nunique(),families=frame.family_id.nunique(),
        target_counts=dict(Counter(frame.property)),metrics=metrics,pretraining=pretraining_infos,
        supervised_splits=len(splits),oof_predictions=len(predictions),configuration=CONFIG,model_names=MODEL_NAMES,
        seed_replicates=1,experimental_values_unchanged=True,external_validation=False,
        safeguards=['No supervised-related source/identity/known-family component in either pretraining pool.',
            'Family protocol uses only carbon-free background; every supervised structure belongs to a carbon-containing organic family.',
            'Same supervised observations, group labels and per-structure weights for all 5 models.',
            'Pretext validation selects its encoder checkpoint; optical outer folds never select epochs or hyperparameters.',
            'Pretrained and random GNN have identical architecture, head warm-up and fine-tuning schedules.',
            'Unknown temperatures never replaced with diffraction temperatures; no monitoring wavelengths or other targets as features.'],
        limitations=['One fixed seed: intervals do not quantify neural initialization variability.',
            'Carbon-free family pretraining is conservative and changes the pretraining domain/size relative to paper protocol.',
            'Fixed, small distance-only GNN; findings apply to this architecture and schedule, not every graph model.',
            'Known family labels are manual broad families; reduced-cell/supercell duplicates remain incompletely certified.'])
    dump(OUT/'results.json',result)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in {'manifest.json','partial_metrics.json'}]
    dump(OUT/'manifest.json',dict(fingerprint=fingerprint,input_sha256=input_hashes,configuration=CONFIG,versions=versions,
        output_sha256={str(p.relative_to(OUT)):sha256_file(p) for p in sorted(files)}))
    print('Saved graph experiment',OUT,flush=True)


if __name__=='__main__':main()
