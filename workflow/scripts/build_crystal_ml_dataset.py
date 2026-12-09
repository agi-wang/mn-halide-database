# /// script
# requires-python = ">=3.10"
# dependencies = ["gemmi==0.7.5", "numpy==2.2.6", "ase==3.29.0"]
# ///
# -*- coding: utf-8 -*-
"""Build whole-composition periodic graphs, admission decisions and cited labels.

Run: uv run scripts/build_crystal_ml_dataset.py
No quantum calculations, label interpolation, imputation or fitted preprocessing.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import zipfile

import ase
from ase import Atoms
from ase.neighborlist import neighbor_list
import gemmi
import numpy as np
import scipy

from cif_sites import ELEMENTS, element_of_label
from idem import atomic_write_text, sha256_file
from screen_cif_library import geometry_key, parse_document, tag

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT/'05_deliverables/cif_screen'
OUT = ROOT/'03_features/crystal_ml'
TARGETS = ROOT/'03_curated/collected/reviewed_structure_properties.csv'
FAMILIES = ROOT/'03_features/reviewed_material_families.csv'
BASELINE = ROOT/'04_models/channel_baseline'
CUTOFF = 5.0
SHARD_SIZE = 256
TIER_NAMES = {'A':'有序，暂无当前检查警告', 'B':'有序，需复核几何或来源一致性',
              'C':'无序/部分占位或过近接触，仅供显式处理这些情况的模型',
              'D':'当前无法交付完整周期图，需修复输入'}
ADMISSION_NAMES = {'geometry_candidate':'几何候选；下一步核实电荷、自旋及计算参数',
                   'review_structure':'先核对几何、组成或氢原子完整性',
                   'resolve_disorder':'先确定有序构型、占位或过近接触的处理',
                   'repair_input':'先修复 CIF / 空间群 / 原子信息'}
HARD_FLAGS = {'parse_error','missing_or_invalid_cell','unresolved_space_group',
              'incomplete_atomic_coordinates','unknown_atom_types','invalid_occupancy'}
CONSISTENCY_FLAGS = {'formula_atom_element_mismatch','formula_and_atom_density_differ_over_5pct',
                     'density_disagrees_with_reported_over_5pct','density_outlier_requires_review',
                     'element_inferred_from_label','isolated_graph_nodes'}


def dump(path, data):
    atomic_write_text(str(path),json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=fields or list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows);atomic_write_text(str(path),buf.getvalue())


def compact(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def init_worker():
    global ARCHIVES
    ARCHIVES={}
    # One BLAS thread per worker; graph creation does not need nested parallelism.


def source_bytes(path):
    if '::' not in path:return (ROOT/path).read_bytes()
    archive,member=path.split('::',1)
    if archive not in ARCHIVES:ARCHIVES[archive]=zipfile.ZipFile(ROOT/archive)
    return ARCHIVES[archive].read(member)


def graph_one(item):
    key=item['structure_key'];flags=set(item['flags'])
    row=dict(graph_id=key,graph_status='blocked',quality_tier='D',quality_flags='',
             graph_archive='',graph_member='',n_nodes=0,n_edges=0,periodic_edges=0,
             n_hydrogen=0,n_partial_occupancy=0,n_disordered=0,n_isolated_nodes=0,
             excluded_alternative_edges=0,min_edge_distance_A='',max_distance_residual_A=0.,
             dft_admission='repair_input',dft_ready=0,electronic_settings='not_verified',
             error='',npz_sha256='')
    if flags&HARD_FLAGS or item['quality'] in {'geometry_unavailable','parse_error'}:
        row['quality_flags']=';'.join(sorted(flags));return row,None
    try:
        blob=source_bytes(item['path'])
        if hashlib.sha256(blob).hexdigest() not in item['source_sha256']:
            raise ValueError('CIF content differs from parsed inventory; reparse first')
        doc,_=parse_document(blob.decode('utf-8',errors='replace'))
        block=next(b for b in doc if b.name==item['block'])
        st=gemmi.make_small_structure_from_block(block)
        for s in st.sites:
            if s.element.name=='X':
                inferred=element_of_label(s.label)
                if inferred in ELEMENTS:s.element=gemmi.Element(inferred)
        if geometry_key(st)!=key:raise ValueError('Geometry fingerprint differs from inventory')
        if st.spacegroup is None:raise ValueError('Space group unresolved')
        labels=list(block.find_values('_atom_site_label'))
        assembly_values=list(block.find_values('_atom_site_disorder_assembly'))
        assembly_by_label={gemmi.cif.as_string(label):gemmi.cif.as_string(value)
                           for label,value in zip(labels,assembly_values)}
        asu_by_label={s.label:i for i,s in enumerate(st.sites)}
        if len(asu_by_label)!=len(st.sites):raise ValueError('Duplicate atom labels require explicit identity repair')
        sites=[s for s in st.get_all_unit_cell_sites() if s.occ>0]
        if not sites:raise ValueError('No occupied atomic sites')
        if any(s.element.atomic_number==0 or not math.isfinite(s.occ) or s.occ>1.01 or
               not all(math.isfinite(v) for v in s.fract) for s in sites):
            raise ValueError('Invalid element, occupancy or fractional position')
        sites.sort(key=lambda s:(asu_by_label[s.label],*(round(v%1,10) for v in s.fract)))
        z=np.array([s.element.atomic_number for s in sites],dtype=np.int16)
        frac=np.array([[v%1 for v in s.fract] for s in sites],dtype=np.float64)
        cell=np.asarray(st.cell.orth.mat,dtype=np.float64).T
        pos=frac@cell;occ=np.array([s.occ for s in sites],dtype=np.float32)
        group=np.array([s.disorder_group for s in sites],dtype=np.int32)
        # Missing assembly with nonzero groups is treated as one unknown assembly.
        assemblies=[assembly_by_label.get(s.label,'?') for s in sites]
        assembly_vocab={v:i for i,v in enumerate(sorted(set(assemblies)))}
        assembly=np.array([assembly_vocab[v] for v in assemblies],dtype=np.int32)
        atoms=Atoms(numbers=z,positions=pos,cell=cell,pbc=True)
        i,j,shifts,dist=neighbor_list('ijSd',atoms,CUTOFF,self_interaction=False)
        alternatives=(group[i]!=0)&(group[j]!=0)&(np.abs(group[i])!=np.abs(group[j]))&(assembly[i]==assembly[j])
        row['excluded_alternative_edges']=int(alternatives.sum())
        i,j,shifts,dist=i[~alternatives],j[~alternatives],shifts[~alternatives],dist[~alternatives]
        coincident=dist<1e-6
        if coincident.any():flags.add('coincident_distinct_sites')
        # Distinct coincident sites stay as nodes and flag the graph as an average/disordered model.
        i,j,shifts,dist=i[~coincident],j[~coincident],shifts[~coincident],dist[~coincident]
        order=np.lexsort((shifts[:,2],shifts[:,1],shifts[:,0],j,i))
        i,j,shifts,dist=i[order],j[order],shifts[order],dist[order]
        if len(dist) and np.any(dist<np.where((z[i]==1)|(z[j]==1),.35,.65)):
            flags.add('very_short_graph_contacts')
        if len(dist) and ((dist>CUTOFF+1e-6).any() or not np.isfinite(dist).all()):
            raise ValueError('Invalid cutoff distances')
        residual=float(np.max(np.abs(np.linalg.norm(pos[j]+shifts@cell-pos[i],axis=1)-dist))) if len(dist) else 0.
        if residual>1e-7:raise ValueError('Periodic shift/distance inconsistency')
        isolated=int((np.bincount(i,minlength=len(z))==0).sum())
        if isolated:flags.add('isolated_graph_nodes')
        partial=int((np.abs(occ-1)>1e-6).sum());disordered=int((group!=0).sum())
        if partial or disordered:flags.add('expanded_disorder_or_partial_occupancy')
        disordered_model=partial or disordered or bool(flags&{'coincident_distinct_sites','very_short_graph_contacts'})
        tier='C' if disordered_model else 'B' if flags else 'A'
        admission='resolve_disorder' if tier=='C' else 'review_structure' if flags&CONSISTENCY_FLAGS else 'geometry_candidate'
        arrays=dict(z=z,frac=frac,pos=pos,cell=cell,pbc=np.ones(3,dtype=bool),occupancy=occ,
                    asu_index=np.array([asu_by_label[s.label] for s in sites],dtype=np.int32),
                    atom_label=np.array([s.label for s in sites]),disorder_group=group,
                    disorder_assembly=np.array(assemblies),
                    edge_index=np.stack([i,j]).astype(np.int32),edge_shift=shifts.astype(np.int32),
                    edge_distance=dist.astype(np.float32))
        out=io.BytesIO();np.savez_compressed(out,**arrays);data=out.getvalue()
        row.update(graph_status='built',quality_tier=tier,n_nodes=len(z),n_edges=len(i),
                   periodic_edges=int(np.any(shifts!=0,axis=1).sum()),n_hydrogen=int((z==1).sum()),
                   n_partial_occupancy=partial,n_disordered=disordered,n_isolated_nodes=isolated,
                   min_edge_distance_A=float(dist.min()) if len(dist) else '',
                   max_distance_residual_A=residual,dft_admission=admission,
                   npz_sha256=hashlib.sha256(data).hexdigest())
        row['quality_flags']=';'.join(sorted(flags))
        return row,data
    except Exception as exc:
        row.update(quality_flags=';'.join(sorted(flags|{'graph_build_error'})),error=str(exc))
        return row,None


def identifiers(path):
    name=Path(path.split('::')[-1]).name
    if re.fullmatch(r'\d{7}\.cif',name,re.I) and path.startswith(('01_structures/cifs/','00_raw/cod/')):
        return ['COD:'+name[:-4]]
    match=re.fullmatch(r'CCDC[_:](\d+)\.cif',name,re.I)
    return ['CCDC:'+match[1]] if match else []


def assign_splits(rows):
    parent=list(range(len(rows)));seen={}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(rows):
        keys=[('doi',v) for v in json.loads(r['source_dois'])]+[('identity',v) for v in json.loads(r['source_ids'])]+[('family',v) for v in json.loads(r['known_family_ids'])]
        for key in keys:
            if key in seen:parent[find(i)]=find(seen[key])
            else:seen[key]=i
    members=defaultdict(list)
    for i,r in enumerate(rows):members[find(i)].append(r['graph_id'])
    groups={k:hashlib.sha256('|'.join(sorted(v)).encode()).hexdigest() for k,v in members.items()}
    for i,r in enumerate(rows):
        digest=groups[find(i)];bucket=int(digest[:12],16)%100
        r['split_group']='G-'+digest[:16]
        r['default_split']='test' if bucket<10 else 'validation' if bucket<20 else 'train'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--metadata-only',action='store_true',help='Explicitly reuse verified graph archives; refresh provenance/labels/splits only. Does not change the graph algorithm.')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    loader=ROOT/'scripts/crystal_dataset.py'
    inputs=[SCREEN/'modeling_features.jsonl',SCREEN/'all_cifs.json',SCREEN/'feature_schema.json',
            TARGETS,FAMILIES,BASELINE/'group_membership.csv',BASELINE/'split_manifest.csv',
            ROOT/'scripts/screen_cif_library.py',ROOT/'scripts/cif_sites.py',Path(__file__),loader]
    input_hashes={str(p.relative_to(ROOT)):sha256_file(p) for p in inputs}
    versions=dict(gemmi=gemmi.__version__,ase=ase.__version__,numpy=np.__version__,scipy=scipy.__version__)
    fingerprint=hashlib.sha256(compact([input_hashes,versions,CUTOFF,SHARD_SIZE]).encode()).hexdigest()
    manifest_path=OUT/'manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if old.get('fingerprint')==fingerprint and all((OUT/p).exists() and sha256_file(OUT/p)==h for p,h in old['output_sha256'].items()):
            print('Unchanged inputs and outputs: skip',OUT,flush=True);return
    cached_rows=None
    if args.metadata_only:
        if not manifest_path.exists():raise SystemExit('No complete graph dataset to reuse.')
        old=json.loads(manifest_path.read_text())
        unchanged=[ROOT/'scripts/screen_cif_library.py',ROOT/'scripts/cif_sites.py']
        geometry_unchanged=True
        for path in [SCREEN/'modeling_features.jsonl',SCREEN/'all_cifs.json']:
            key=str(path.relative_to(ROOT));digest=old['input_sha256'][key]
            if digest==sha256_file(path):continue
            # A channel-only label refresh may change JSON bytes while keeping
            # every source/geometry/quality field identical. Verify all rows.
            import zipfile as _zipfile
            with _zipfile.ZipFile(ROOT/'04_models/audits/channel_refinement/previous_inputs.zip') as archive:
                previous=archive.read(key)
            if hashlib.sha256(previous).hexdigest()!=digest:raise ValueError('Previous geometry input snapshot mismatch')
            prior=[json.loads(line) for line in previous.decode().splitlines()] if path.suffix=='.jsonl' else json.loads(previous)
            current=[json.loads(line) for line in path.read_text().splitlines()] if path.suffix=='.jsonl' else json.loads(path.read_text())
            labels={'legacy_assigned_properties','verified_optical_record_ids','reviewed_target_record_ids','target_values'}
            geometry_unchanged=geometry_unchanged and len(prior)==len(current) and all(
                {k:v for k,v in a.items() if k not in labels}=={k:v for k,v in b.items() if k not in labels}
                for a,b in zip(prior,current))
        if old['versions']!=versions or old['cutoff_A']!=CUTOFF or not geometry_unchanged or any(old['input_sha256'].get(str(p.relative_to(ROOT)))!=sha256_file(p) for p in unchanged):
            raise SystemExit('Geometry inputs or dependencies changed; rebuild graphs without --metadata-only.')
        if not all((OUT/p).exists() and sha256_file(OUT/p)==h for p,h in old['output_sha256'].items()):
            raise SystemExit('Cached output fingerprints differ; cannot reuse graphs.')
        cached_rows=read_csv(OUT/'structures.csv')
    models=[json.loads(line) for line in (SCREEN/'modeling_features.jsonl').read_text().splitlines()]
    raw=json.loads((SCREEN/'all_cifs.json').read_text());raw_by_key=defaultdict(list)
    for r in raw:raw_by_key[r.get('geometry_key') or r['sha256']+':'+r.get('block','')].append(r)
    families={r['structure_id']:r for r in read_csv(FAMILIES)}
    label_groups={r['measurement_id']:r for r in read_csv(BASELINE/'group_membership.csv')}
    provenance={};items=[]
    for m in sorted(models,key=lambda r:r['structure_key']):
        records=raw_by_key[m['structure_key']]
        flags=sorted({f for r in records for f in r['flags']})
        paths=m['source_paths'];ids={v for p in paths for v in identifiers(p)}
        for r in records:
            ids.update('CCDC:'+v for v in re.findall(r'\b\d{5,8}\b',str(r.get('ccdc',''))))
        sids={v.removeprefix('COD:') if v.startswith('COD:') else v for v in ids}
        # Reviewed IDs are authoritative for linking labels/families, including noncanonical aliases.
        observed=[label_groups[mid] for mid in m['reviewed_target_record_ids']]
        sids.update(r['structure_id'] for r in observed)
        fs=[families[sid] for sid in sorted(sids) if sid in families]
        dois={r.get('doi','').strip().lower() for r in records if r.get('doi','').strip()}
        dois.update(r['paper_doi'].strip().lower() for r in observed)
        provenance[m['structure_key']]=dict(source_path=m['path'],block=m['block'],formula=m['formula'],
            source_paths=compact(paths),source_sha256=compact(m['source_sha256']),source_ids=compact(sorted(ids)),
            source_dois=compact(sorted(dois)),elements=';'.join(m['elements']),metals=';'.join(m['metals']),
            original_quality=m['quality'],known_family_ids=compact(sorted({f['family_id'] for f in fs})),
            known_family_labels=compact(sorted({f['family_label'] for f in fs})),
            has_reviewed_targets=int(bool(m['reviewed_target_record_ids'])),
            n_reviewed_observations=len(m['reviewed_target_record_ids']))
        items.append({**m,'flags':flags})
    del raw,raw_by_key
    graphs_dir=OUT/'graphs';graphs_dir.mkdir(exist_ok=True)
    if cached_rows is not None:
        shards=sorted(p for p in old['output_sha256'] if p.startswith('graphs/'))
        rows=[]
        int_columns=['n_nodes','n_edges','periodic_edges','n_hydrogen','n_partial_occupancy','n_disordered',
                     'n_isolated_nodes','excluded_alternative_edges','dft_ready']
        for cached in cached_rows:
            row={k:v for k,v in cached.items() if k not in provenance[cached['graph_id']] and k not in {'split_group','default_split'}}
            for key in int_columns:row[key]=int(row[key])
            row['max_distance_residual_A']=float(row['max_distance_residual_A'])
            if row['min_edge_distance_A']!='':row['min_edge_distance_A']=float(row['min_edge_distance_A'])
            rows.append({**row,**provenance[row['graph_id']]})
        print('Reusing verified graph arrays; refreshing metadata only.',flush=True)
    else:
        rows=[];shards=[];archive=None;tmp=None
        try:
            with ProcessPoolExecutor(max_workers=args.workers,initializer=init_worker) as pool:
                for index,(row,data) in enumerate(pool.map(graph_one,items,chunksize=4)):
                    shard_index=index//SHARD_SIZE
                    if index%SHARD_SIZE==0:
                        if archive:archive.close();os.replace(tmp,OUT/shards[-1])
                        name=f'graphs/part-{shard_index:04d}.zip';shards.append(name)
                        tmp=OUT/(name+'.tmp');archive=zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED)
                    if data is not None:
                        member=row['graph_id']+'.npz';info=zipfile.ZipInfo(member,date_time=(1980,1,1,0,0,0))
                        archive.writestr(info,data);row.update(graph_archive=shards[-1],graph_member=member)
                    rows.append({**row,**provenance[row['graph_id']]})
                    if (index+1)%SHARD_SIZE==0:print(index+1,'/',len(items),'graphs processed',flush=True)
            if archive:archive.close();archive=None;os.replace(tmp,OUT/shards[-1])
        finally:
            if archive:archive.close()
            if tmp and tmp.exists():tmp.unlink()
        for p in graphs_dir.glob('part-*.zip'):
            if str(p.relative_to(OUT)) not in shards:p.unlink()
    assign_splits(rows)
    write_csv(OUT/'structures.csv',rows)
    admission_fields=['graph_id','quality_tier','graph_status','dft_admission','dft_ready','electronic_settings',
                      'n_nodes','n_edges','n_hydrogen','n_partial_occupancy','n_disordered','n_isolated_nodes',
                      'quality_flags','source_path','source_ids','error']
    write_csv(OUT/'calculation_admission.csv',[{k:r[k] for k in admission_fields} for r in rows])
    split_fields=['graph_id','split_group','default_split','source_dois','source_ids','known_family_ids','quality_tier']
    write_csv(OUT/'splits.csv',[{k:r[k] for k in split_fields} for r in rows])
    schema=json.loads((SCREEN/'feature_schema.json').read_text())
    feature_cols=schema['numeric_features']+schema['composition_features']
    model_by_key={r['structure_key']:r for r in models}
    write_csv(OUT/'tabular_features.csv',[dict(graph_id=r['graph_id'],**{k:model_by_key[r['graph_id']].get(k) for k in feature_cols}) for r in rows])
    observation_rows=[]
    graph_by_mid={mid:m['structure_key'] for m in models for mid in m['reviewed_target_record_ids']}
    by_key={r['graph_id']:r for r in rows}
    for obs in read_csv(TARGETS):
        key=graph_by_mid[obs['measurement_id']];group=label_groups[obs['measurement_id']]
        observation_rows.append(dict(graph_id=key,graph_available=int(by_key[key]['graph_status']=='built'),
            quality_tier=by_key[key]['quality_tier'],default_split=by_key[key]['default_split'],
            known_family_id=group['family_id'],baseline_paper_group=group['paper_group'],
            baseline_family_group=group['family_group'],label_kind='experimental_reviewed',**obs))
    if len(observation_rows)!=len(read_csv(TARGETS)) or len({r['measurement_id'] for r in observation_rows})!=len(observation_rows):
        raise ValueError('Reviewed observation coverage changed')
    write_csv(OUT/'observations.csv',observation_rows)
    atomic_write_text(str(OUT/'supervised_cv.csv'),(BASELINE/'split_manifest.csv').read_text())
    atomic_write_text(str(OUT/'load_dataset.py'),loader.read_text())
    schema.update(graph_arrays=dict(z='int16 [N], atomic numbers, all elements including H',
        frac='float64 [N,3], wrapped fractional coordinates',pos='float64 [N,3] Å',cell='float64 [3,3] Å; lattice vectors are ROWS',
        pbc='bool [3], all True',occupancy='float32 [N], not replaced by 1',asu_index='int32 [N], source asymmetric-unit index',
        atom_label='unicode [N], original CIF atom labels',disorder_group='int32 [N]',disorder_assembly='unicode [N]',
        edge_index='int32 [2,E], directed source i / neighbor j',edge_shift='int32 [E,3], image shift of j',
        edge_distance='float32 [E] Å; vector = pos[j] + edge_shift @ cell - pos[i]'),
        graph_cutoff_A=CUTOFF,edge_interpretation='Radius neighbors, not chemical bonds; no nearest-neighbor count cap.',
        symmetry='Gemmi get_all_unit_cell_sites: full unit cell, special-position tolerance 0.4 Å; no standardization/relaxation.',
        disorder='Retain occupied alternatives as nodes. Exclude different absolute nonzero groups in the same disorder assembly. Missing assembly is one unknown assembly. C-tier is an average-site representation, not a sampled ordered configuration.',
        quality_tiers=TIER_NAMES,calculation_admission=ADMISSION_NAMES,
        missing_label='No row in observations.csv means missing; never zero. One row per observation, no phase/condition averaging.',
        splits='Hash groups approximately 80/10/10. Transitive union of source DOI, COD/CCDC identity and curated family where known. Same-setting geometry already merged. Families known only for 49 labeled structures; no global family-disjointness certificate or complete reduced-cell equivalence.',
        pretraining='Use default_split=train for inductive training. Held-out graph/label information must not fit preprocessing. For strict family CV additionally curate/exclude unlabeled members of the validation families; supervised_cv alone does not certify an inductive pretrained experiment.')
    dump(OUT/'schema.json',schema)
    artifacts=['structures.csv','calculation_admission.csv','splits.csv','tabular_features.csv',
               'observations.csv','supervised_cv.csv','load_dataset.py','schema.json']+shards
    counts=Counter(r['quality_tier'] for r in rows);admissions=Counter(r['dft_admission'] for r in rows)
    summary=dict(structure_records=len(rows),graphs_built=sum(r['graph_status']=='built' for r in rows),
        quality_counts=dict(sorted(counts.items())),quality_names=TIER_NAMES,admission_counts=dict(admissions),admission_names=ADMISSION_NAMES,
        nodes=sum(r['n_nodes'] for r in rows),directed_edges=sum(r['n_edges'] for r in rows),periodic_edges=sum(r['periodic_edges'] for r in rows),
        n_shards=len(shards),cutoff_A=CUTOFF,reviewed_observations=len(observation_rows),
        reviewed_structures=len({r['graph_id'] for r in observation_rows}),
        reviewed_graph_observations=sum(r['graph_available'] for r in observation_rows),
        split_counts=dict(Counter(r['default_split'] for r in rows)),
        split_quality_counts={s:dict(Counter(r['quality_tier'] for r in rows if r['default_split']==s)) for s in ['train','validation','test']},
        max_nodes=max(r['n_nodes'] for r in rows),max_edges=max(r['n_edges'] for r in rows),
        blocked_errors=dict(Counter(r['error'] or r['quality_flags'] for r in rows if r['graph_status']!='built')),
        dft_ready=0,quantum_calculations_performed=False,experimental_values_unchanged=True,
        scope='all compositions/all available atoms; no invented sites or labels',
        scientific_limits=['C-tier graphs require explicit occupancy/disorder treatment; default loader selects A/B.',
            'Geometry candidate is not an approved quantum input: charge, oxidation/spin, method and convergence remain unverified.',
            'Hydrogen absent from a CIF is not automatically reconstructed; formula/atom mismatch flags require review.',
            'Split grouping does not prove all cross-setting duplicates or unlabeled chemical relatives are resolved.'])
    summary['dataset_bytes_without_manifest_readme_summary']=sum((OUT/p).stat().st_size for p in artifacts)
    dump(OUT/'summary.json',summary);artifacts.append('summary.json')
    readme=f'''# 全组分晶体机器学习基础数据集\n\n由 `uv run scripts/build_crystal_ml_dataset.py` 生成。\n\n{len(rows):,} 条结构记录，{summary['graphs_built']:,} 个周期图；原始 CIF 未改写。\n质量分类：{compact(dict(counts))}。计算准入：{compact(dict(admissions))}。\n\n- `structures.csv`：全部记录、图定位、质量/准入理由、原始路径/标识/DOI 和默认划分。JSON 列用 json.loads 读取。\n- `graphs/part-*.zip`：按图随机读取的压缩 NPZ（无 pickle），共 {len(shards)} 片。保留完整元素、H、占位、无序、晶胞和跨胞边。\n- `tabular_features.csv`：机器学习原始特征；缺失为空，空间群编号按类别处理；没有混入监督目标。\n- `observations.csv`：{len(observation_rows)} 条逐条件审核实验观察，{summary['reviewed_structures']} 个结构，{summary['reviewed_graph_observations']} 条有图；单位、晶型、温度、激发/监测、DOI/PDF 页码和原文均保留。空标签不等于 0。\n- `calculation_admission.csv`：每条结构的计算准入及原因。geometry_candidate 只表示几何候选，尚需核实电荷、氧化态/自旋、方法、基组/赝势及收敛。没有运行 DFT、声子或激发态计算。\n- `splits.csv`：论文/结构身份/已知家族传递合组后按组哈希约 80/10/10 划分；比例不强制。人工家族仅覆盖已审核结构，不能宣称全库家族互斥。\n- `supervised_cv.csv`：当前按通道任务的留组折，可按 measurement_id 连接 observations.csv；只覆盖样本量足够且通过质量筛选的任务，不是图模型成绩。\n- `schema.json`：数组形状、单位、周期向量公式、无序及质量政策。\n- `load_dataset.py`：仅需 NumPy 的加载器，提供可选 PyTorch Geometric 转换；默认仅取 A/B 图，明确选择后才读 C。\n\n```python\nfrom load_dataset import iter_graphs, to_pyg\nfor meta, graph in iter_graphs(".", split="train", tiers=("A", "B")):\n    # graph 是 NumPy 数组字典；没有拟合标准化，也没有给无标签晶体填充预测\n    data = to_pyg(graph)  # 可选，需另装 torch / torch_geometric\n    break\n```\n\n坐标约定：cell 每行是一根晶格矢量，pos = frac @ cell。\n边 i→j 的向量为 pos[j] + edge_shift @ cell - pos[i]。\n5 Å 内包含所有周期像，不截断为固定邻居个数，保留 i=j 的非零周期平移边；不包含原子自身的零平移边。\n几何、原子标签保持 Gemmi 对原 CIF 的展开；空间群特殊位置合并容差为 0.4 Å。\nC 类为占位平均图，不能直接当成一个确定的有序微观构型。\n\n只在训练部分拟合插补/编码/缩放；严格跨家族实验需进一步识别并排除验证家族的无标签近亲。\n不能用本模型的预测回填为实测性质，也不能把全库预训练后的验证称为完全未见结构的归纳验证。\n历史 `04_models/gnn_graphs.pkl` 及旧目录/旧标签脚本不属于本数据集。\n'''
    atomic_write_text(str(OUT/'README.md'),readme);artifacts.append('README.md')
    dump(manifest_path,dict(fingerprint=fingerprint,input_sha256=input_hashes,versions=versions,
        cutoff_A=CUTOFF,shard_size=SHARD_SIZE,output_sha256={p:sha256_file(OUT/p) for p in artifacts}))
    print(compact(summary),flush=True)


if __name__=='__main__':main()
