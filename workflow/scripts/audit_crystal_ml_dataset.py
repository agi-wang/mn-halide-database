#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Scientific integrity audit of delivered graph arrays and provenance.

Not a unit/integration suite. Recompute geometry, partition overlap and source
agreement on the actual delivered dataset. Does not modify raw inputs.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from idem import atomic_write_text, sha256_file

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'03_features/crystal_ml'


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def inspect_shard(item):
    name,rows=item;failures=[];max_residual=0.;total_nodes=0;total_edges=0;periodic=0
    with zipfile.ZipFile(OUT/name) as archive:
        if set(archive.namelist())!={r['graph_member'] for r in rows}:failures.append('shard membership differs')
        for row in rows:
            key=row['graph_id'];blob=archive.read(row['graph_member'])
            if hashlib.sha256(blob).hexdigest()!=row['npz_sha256']:failures.append(key+': NPZ hash mismatch')
            with np.load(io.BytesIO(blob),allow_pickle=False) as f:g={k:f[k] for k in f.files}
            z,frac,pos,cell,occ=g['z'],g['frac'],g['pos'],g['cell'],g['occupancy']
            edges,shifts,dist=g['edge_index'],g['edge_shift'],g['edge_distance'];i,j=edges
            n=len(z);e=len(dist);total_nodes+=n;total_edges+=e;periodic+=int(np.any(shifts!=0,axis=1).sum())
            okay=(n==int(row['n_nodes']) and e==int(row['n_edges']) and edges.shape==(2,e) and shifts.shape==(e,3)
                  and cell.shape==(3,3) and frac.shape==pos.shape==(n,3) and len(occ)==n and
                  np.all((z>=1)&(z<=118)) and np.all((occ>0)&(occ<=1.01)) and
                  np.all(frac>=0) and np.all(frac<1) and np.all(np.isfinite(pos)) and
                  np.all(np.isfinite(cell)) and np.linalg.det(cell)>0 and np.all(g['pbc']) and
                  np.allclose(frac@cell,pos,rtol=0,atol=1e-9))
            if e:
                okay=okay and int(edges.min())>=0 and int(edges.max())<n and np.all(dist>0) and np.all(dist<=5.000001)
                residual=float(np.max(abs(np.linalg.norm(pos[j]+shifts@cell-pos[i],axis=1)-dist)))
                max_residual=max(max_residual,residual);okay=okay and residual<1e-5
                pairs=np.column_stack([i,j,shifts]);reverse=np.column_stack([j,i,-shifts])
                sort=lambda a:a[np.lexsort(tuple(a[:,k] for k in range(4,-1,-1)))]
                pairs=sort(pairs);okay=okay and np.array_equal(pairs,sort(reverse)) and not np.any(np.all(pairs[1:]==pairs[:-1],axis=1))
                okay=okay and not np.any((i==j)&np.all(shifts==0,axis=1))
                groups=g['disorder_group'];assemblies=g['disorder_assembly']
                okay=okay and not np.any((groups[i]!=0)&(groups[j]!=0)&(abs(groups[i])!=abs(groups[j]))&(assemblies[i]==assemblies[j]))
            if row['quality_tier'] in {'A','B'}:okay=okay and np.all(abs(occ-1)<1e-6) and np.all(g['disorder_group']==0)
            if not okay:failures.append(key+': array/geometry/reverse-edge/occupancy inconsistency')
    return dict(shard=name,graphs=len(rows),nodes=total_nodes,edges=total_edges,periodic_edges=periodic,
                max_distance_residual_A=max_residual,failures=failures)


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());rows=read_csv(OUT/'structures.csv')
    checks={};checks['all_input_fingerprints_match']=all(sha256_file(ROOT/p)==h for p,h in manifest['input_sha256'].items())
    checks['all_output_fingerprints_match']=all(sha256_file(OUT/p)==h for p,h in manifest['output_sha256'].items())
    original=[json.loads(line) for line in (ROOT/'05_deliverables/cif_screen/modeling_features.jsonl').read_text().splitlines()]
    checks['all_15850_inventory_records_preserved']=len(rows)==15850 and {r['graph_id'] for r in rows}=={r['structure_key'] for r in original}
    by_shard=defaultdict(list)
    for row in rows:
        if row['graph_status']=='built':by_shard[row['graph_archive']].append(row)
    with ProcessPoolExecutor(max_workers=4) as pool:details=list(pool.map(inspect_shard,sorted(by_shard.items())))
    checks['all_graph_arrays_and_periodic_geometry_consistent']=not any(r['failures'] for r in details)
    declared=json.loads((OUT/'summary.json').read_text())
    checks['counts_match_summary']=(sum(d['graphs'] for d in details)==declared['graphs_built'] and
        sum(d['nodes'] for d in details)==declared['nodes'] and sum(d['edges'] for d in details)==declared['directed_edges'] and
        sum(d['periodic_edges'] for d in details)==declared['periodic_edges'])
    for column in ['source_dois','source_ids','known_family_ids']:
        assignments=defaultdict(set)
        for r in rows:
            for value in json.loads(r[column]):assignments[value].add(r['default_split'])
        checks['zero_split_overlap_'+column]=all(len(v)==1 for v in assignments.values())
    cod_ids={'COD:'+p.stem for p in (ROOT/'01_structures/cifs').glob('*.cif') if re.fullmatch(r'\d{7}',p.stem)}
    with zipfile.ZipFile(ROOT/'00_raw/cod/pool_unused_cifs.zip') as archive:
        cod_ids.update('COD:'+Path(name).stem for name in archive.namelist() if re.fullmatch(r'\d{7}\.cif',Path(name).name))
    checks['COD_identifiers_exist_in_authoritative_pool']=all(v in cod_ids for r in rows for v in json.loads(r['source_ids']) if v.startswith('COD:'))
    target=read_csv(ROOT/'03_curated/collected/reviewed_structure_properties.csv');observations=read_csv(OUT/'observations.csv')
    obs_by_mid={r['measurement_id']:r for r in observations}
    checks['all_canonical_experimental_observations_unchanged']=(len(obs_by_mid)==len(observations)==len(target) and
        all(all(obs_by_mid[r['measurement_id']][k]==v for k,v in r.items()) for r in target))
    original_links={t['measurement_id']:r['structure_key'] for r in original for t in (r['target_values'] or [])}
    checks['all_reviewed_structure_links_preserved']=all(r['graph_id']==original_links[r['measurement_id']] for r in observations)
    checks['no_supervised_targets_in_feature_table']=not({'value_si','emission_nm','plqy_pct','lifetime','fwhm_nm','monitoring_nm'}&set(read_csv(OUT/'tabular_features.csv')[0]))
    checks['no_quantum_results_claimed']=all(r['dft_ready']=='0' and r['electronic_settings']=='not_verified' for r in rows) and declared['quantum_calculations_performed'] is False
    # Independent exhaustive periodic-image enumeration for representative actual
    # small/oblique cells. This checks completeness, including images beyond ±1.
    candidates=sorted([r for r in rows if r['graph_status']=='built' and int(r['n_nodes'])<=12],key=lambda r:r['graph_id'])[:12]
    brute=[]
    for row in candidates:
        with zipfile.ZipFile(OUT/row['graph_archive']) as a:
            with np.load(io.BytesIO(a.read(row['graph_member'])),allow_pickle=False) as f:g={k:f[k] for k in f.files}
        inverse=np.linalg.inv(g['cell']);bounds=np.ceil(5*np.linalg.norm(inverse,axis=0)+1).astype(int)
        expected=set();n=len(g['z'])
        for shift in itertools.product(*(range(-b,b+1) for b in bounds)):
            vector=g['pos'][None,:,:]+np.array(shift)@g['cell']-g['pos'][:,None,:]
            d=np.linalg.norm(vector,axis=2)
            for i,j in zip(*np.where((d>1e-6)&(d<5.0))):
                groups=g['disorder_group'];assembly=g['disorder_assembly']
                if groups[i] and groups[j] and abs(groups[i])!=abs(groups[j]) and assembly[i]==assembly[j]:continue
                expected.add((int(i),int(j),*shift))
        delivered={tuple(v) for v in np.column_stack([g['edge_index'].T,g['edge_shift']])}
        brute.append(dict(graph_id=row['graph_id'],nodes=n,image_bounds=bounds.tolist(),edges=len(expected),matches=expected==delivered))
    checks['independent_periodic_image_enumeration']=len(brute)>0 and all(r['matches'] for r in brute)
    report=dict(all_passed=all(checks.values()),checks=checks,graphs_checked=sum(d['graphs'] for d in details),
        max_distance_residual_A=max(d['max_distance_residual_A'] for d in details),
        quality_counts=dict(Counter(r['quality_tier'] for r in rows)),shards=details,independent_image_enumeration=brute)
    atomic_write_text(str(OUT/'validation.json'),json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in {'shards','independent_image_enumeration'}},ensure_ascii=False,indent=2))
    if not report['all_passed']:raise SystemExit('Dataset audit found inconsistencies; see validation.json')


if __name__=='__main__':main()
