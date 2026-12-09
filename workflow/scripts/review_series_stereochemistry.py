#!/usr/bin/env python3
"""Research check of alanine handedness and signed 3x3x3 periodic chain graphs.

Geometric sign is not a CIP R/S assignment or a general periodic-isomorphism proof.
"""
import io,zipfile,json,itertools,hashlib,re
from pathlib import Path
from analyze_research_series import connectivity,RADIUS,SYMBOLS,ROOT,OUT,normid
from idem import sha256_file
from build_research_matrix import dump
import numpy as np,pandas as pd,networkx as nx
from collections import Counter,defaultdict
DATA=ROOT/'03_features/crystal_ml'
def stereo(g,row,factor):
    z=g['z'];i,j=g['edge_index'];sy=[SYMBOLS[int(n)] for n in z];rr=np.array([RADIUS.get(s,1.61 if s=='Mn' else 0) for s in sy]);dist=g['edge_distance']
    keep=(dist>.35)&(dist<factor*(rr[i]+rr[j]));adj=defaultdict(list)
    for (a,b),shift in zip(g['edge_index'][:,keep].T,g['edge_shift'][keep]):adj[int(a)].append((int(b),shift.astype(int)))
    organic=connectivity(g,row,factor); ligands=[]
    for group in organic['groups'].values():
        for h,_ in group:
            comp=set(h.nodes);alpha=[]
            for a in comp:
                if z[a]!=6:continue
                nn=adj[a];nit=[(b,s) for b,s in nn if z[b]==7];hh=[(b,s) for b,s in nn if z[b]==1];cc=[(b,s) for b,s in nn if z[b]==6]
                carbox=[(b,s) for b,s in cc if sum(z[c]==8 for c,v in adj[b])==2]
                other=[(b,s) for b,s in cc if (b,s.tolist()) not in [(b0,s0.tolist()) for b0,s0 in carbox]]
                if len(nit)==len(hh)==len(carbox)==len(other)==1:
                    vectors=[g['pos'][b]+s@g['cell']-g['pos'][a] for b,s in [nit[0],carbox[0],other[0],hh[0]]]
                    determinant=np.linalg.det(np.stack([v-vectors[-1] for v in vectors[:3]]))
                    if abs(determinant)<1e-4:raise ValueError('Degenerate chiral coordinate tetrahedron')
                    alpha.append((a,1 if determinant>0 else -1))
            if len(alpha)!=1:raise ValueError('alanine stereo center unresolved '+str(alpha))
            start=alpha[0][0];images={start:np.zeros(3,dtype=int)};todo=[start]
            while todo:
                a=todo.pop()
                for b,shift in adj[a]:
                    if b in comp and b not in images:images[b]=images[a]+shift;todo.append(b)
            mn_links=set()
            for a in comp:
                if z[a]==8:
                    for b,shift in adj[a]:
                        if z[b]==25:mn_links.add((b,tuple(images[a]+shift)))
            ligands.append(dict(alpha=start,hand=alpha[0][1],mn_links=sorted(mn_links)))
    mn_ids=np.where(z==25)[0];net=nx.Graph();dims=range(3)
    for image in itertools.product(dims,repeat=3):
        for mn in mn_ids:net.add_node(('M',int(mn),image),kind='Mn')
        for n,l in enumerate(ligands):
            key=('L',n,image);net.add_node(key,kind='A+' if l['hand']==1 else 'A-')
            for mn,shift in l['mn_links']:
                q=tuple((np.array(image)+shift)%3);net.add_edge(key,('M',int(mn),q))
    return dict(ligand_hands=dict(Counter(l['hand'] for l in ligands)),bridge_multiplicities=dict(Counter(len(l['mn_links']) for l in ligands)),
        wl=nx.weisfeiler_lehman_graph_hash(net,node_attr='kind',iterations=6),graph=net)


def main():
    meta=pd.read_csv(DATA/'structures.csv',dtype=str).fillna('').set_index('graph_id')
    series=pd.read_csv(ROOT/'03_curated/collected/series.csv',dtype=str).fillna('')
    registry=pd.read_csv(ROOT/'03_curated/collected/structures.csv',dtype=str).fillna('').set_index('structure_id')
    keys={p:k for k,r in meta.iterrows() for p in json.loads(r.source_paths)}
    member_rows=[]
    for r in series[series.series_id.isin(['S3734','S4306'])].itertuples():
        sid=normid(r.structure_id);cif=registry.loc[sid,'cif_path']
        member_rows.append(dict(series_id=r.series_id,structure_id=sid,cif_path=cif,graph_id=keys[cif]))
    members=pd.DataFrame(member_rows)
    res={};graphs={};inputs=[DATA/'structures.csv',ROOT/'03_curated/collected/series.csv',ROOT/'03_curated/collected/structures.csv',Path(__file__),ROOT/'scripts/analyze_research_series.py'];comparisons=[]
    for sid in ['S3734','S4306']:
        for r in members[members.series_id==sid].itertuples():
            row=meta.loc[r.graph_id]
            with zipfile.ZipFile(DATA/row.graph_archive) as a:blob=a.read(row.graph_member)
            if hashlib.sha256(blob).hexdigest()!=row.npz_sha256:raise ValueError('Periodic graph fingerprint differs')
            with np.load(io.BytesIO(blob),allow_pickle=False) as f:g={k:f[k] for k in f.files}
            cif=ROOT/r.cif_path;inputs.append(cif)
            flack=re.search(r'^_refine_ls_abs_structure_Flack\s+(\S+)',cif.read_text(),re.M)
            res[r.structure_id]=dict(graph_id=r.graph_id,npz_sha256=row.npz_sha256,reported_Flack=flack[1] if flack else '',cutoffs={})
            for factor in [1.15,1.25]:
                d=stereo(g,row.to_dict(),factor);graphs[(r.structure_id,factor)]=d.pop('graph');res[r.structure_id]['cutoffs'][factor]=d
    for sid in ['S3734','S4306']:
        ids=members[members.series_id==sid].structure_id.tolist();a=ids[0]
        for b in ids[1:]:
            for factor in [1.15,1.25]:
                same=nx.is_isomorphic(graphs[(a,factor)],graphs[(b,factor)],node_match=lambda x,y:x['kind']==y['kind'])
                comparisons.append(dict(series_id=sid,left_structure_id=a,right_structure_id=b,radius_factor=factor,signed_3x3x3_graph_isomorphic=same))
    result=dict(all_pairs_pass=all(r['signed_3x3x3_graph_isomorphic'] for r in comparisons),structures=res,comparisons=comparisons,
        definition='Signed volume at alpha C, with ordered N/carboxyl-C/other-C/H branches; sign is not a CIP assignment. Element/contact and signed ligand–Mn incidence graphs compared in 3x3x3 periodic cells at both radius factors. This is finite periodic-cell evidence, not a theorem of infinite-net equivalence.',
        input_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in inputs})
    dump(OUT/'alanine_chain_stereochemistry.json',result)
    print(json.dumps(dict(all_pairs_pass=result['all_pairs_pass'],structures=len(res),comparisons=len(comparisons)),indent=2))


if __name__ == "__main__":
    main()
