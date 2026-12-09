#!/usr/bin/env python3
"""Extract complete neutral mononuclear molecules from the seven reviewed CIFs."""
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import zipfile

import networkx as nx
import numpy as np
import pandas as pd

from analyze_research_series import RADIUS, SYMBOLS
from build_research_matrix import ROOT, dump
from idem import sha256_file

OUT = ROOT / '04_models/seven_crystal_physics'
DATA = ROOT / '03_features/crystal_ml'
SELECTED = ROOT / '04_models/research_exploration/optical_control_materials.csv'


def molecular_component(graph, factor):
    z = graph['z']; i,j = graph['edge_index']
    radii = np.array([1.61 if n == 25 else RADIUS.get(SYMBOLS[int(n)],0) for n in z])
    keep = (graph['edge_distance'] > .35) & (graph['edge_distance'] <= factor*(radii[i]+radii[j]))
    keep &= ~((z[i] == 25) & (z[j] == 25))
    net = nx.Graph(); net.add_nodes_from(range(len(z)))
    net.add_edges_from(graph['edge_index'][:,keep].T.tolist())
    start = int(np.where(z == 25)[0][0])
    component = set(nx.node_connected_component(net,start))
    adjacency = defaultdict(list)
    for (a,b),shift in zip(graph['edge_index'][:,keep].T,graph['edge_shift'][keep]):
        if a in component and b in component: adjacency[int(a)].append((int(b),shift.astype(int)))
    images = {start:np.zeros(3,dtype=int)};todo = [start]
    while todo:
        a = todo.pop()
        for b,shift in adjacency[a]:
            expected = images[a]+shift
            if b not in images:images[b] = expected;todo.append(b)
            elif not np.array_equal(images[b],expected):raise ValueError('Selected component is periodic, not a molecule')
    order = [start]+sorted(component-{start})
    positions = np.array([graph['pos'][a]+images[a]@graph['cell']-graph['pos'][start] for a in order])
    return order, positions, net


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    selected = pd.read_csv(SELECTED,dtype=str)
    meta = pd.read_csv(DATA/'structures.csv',dtype=str).fillna('').set_index('graph_id')
    keys = {p:key for key,r in meta.iterrows() for p in json.loads(r.source_paths)}
    rows = []
    for r in selected.itertuples():
        key = keys[r.cif_path];m = meta.loc[key]
        if m.quality_tier not in {'A','B'}:raise ValueError('Unordered structure')
        with zipfile.ZipFile(DATA/m.graph_archive) as archive:blob = archive.read(m.graph_member)
        if hashlib.sha256(blob).hexdigest() != m.npz_sha256:raise ValueError('Source graph changed')
        with np.load(io.BytesIO(blob),allow_pickle=False) as a:graph = {k:a[k] for k in a.files}
        first,coords,net = molecular_component(graph,1.15)
        second,_,_ = molecular_component(graph,1.25)
        if first != second:raise ValueError('Molecular identity depends on distance cutoff')
        zs = graph['z'][first];formula = dict(Counter(SYMBOLS[int(z)] for z in zs))
        if formula.get('Mn') != 1 or sum(formula.get(x,0) for x in ['Cl','Br','I']) != 2:raise ValueError('Not an intact MnX2 neutral-ligand complex')
        if (sum(int(z) for z in zs)-5)%2:raise ValueError('Electron count incompatible with sextet')
        directory = OUT/r.structure_id;directory.mkdir(exist_ok=True)
        path = directory/'crystal_molecule.xyz'
        text = str(len(first))+'\n'+f'{r.structure_id}; intact neutral Mn(II) molecule; charge=0 multiplicity=6; CIF-derived, gas-phase model\n'
        text += ''.join(f'{SYMBOLS[int(z)]:2s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n' for z,p in zip(zs,coords))
        path.write_text(text)
        n_mn = int(sum(graph['z'] == 25));components = list(nx.connected_components(net))
        excluded = [dict(Counter(SYMBOLS[int(graph['z'][a])] for a in comp)) for comp in components if not any(graph['z'][a] == 25 for a in comp)]
        row = dict(structure_id=r.structure_id,series_id=r.series_ids,cif_path=r.cif_path,cif_sha256=sha256_file(ROOT/r.cif_path),
            graph_id=key,npz_sha256=m.npz_sha256,graph_quality=m.quality_tier,source_doi=r.source_doi,n_atoms=len(first),formula=formula,
            charge=0,spin_2S=5,multiplicity=6,mn_index=0,n_equivalent_molecules_in_cell=n_mn,
            excluded_components_in_cell=excluded,source_atom_indices=first,xyz_path=str(path.relative_to(ROOT)),xyz_sha256=sha256_file(path),
            charge_spin_evidence='Primary identities [MnX2(DPEPO)] or [MnX2(L)2], neutral phosphoryl ligands and two X(-), Mn(II) high-spin d5. No covalent cuts or electron-parity spin fallback.',
            scope='Isolated complete molecule; lattice solvent and packing omitted, explicitly recorded. Symmetry copies are not additional independent samples.')
        dump(directory/'input.json',row);rows.append(row)
    protocol = dict(version='seven-crystals-v1',geometry_vibration=dict(method='spin-polarized GFN2-xTB',backend='tblite 0.7.0 / ASE 3.29.0',charge=0,multiplicity=6,
        spin_polarization=1.0,accuracy=.1,electronic_temperature_K=300,max_scc_iterations=500,
        optimizer='BFGS',maxstep_A=.1,fmax_eV_A=.005,max_steps=1500,finite_difference_delta_A=.01,nfree=2,
        rigid_body_projection='Mass-weighted translations and rotations projected out before diagonalization; report signed frequencies, do not delete internal imaginary modes.',
        environment='Gas phase; no periodic boundaries, solvent continuum or lattice embedding. Electronic smearing temperature is not the experimental sample temperature.'),
        electronic=dict(method='UKS PBE0',basis='def2-SVP',auxbasis='def2-universal-jkfit',density_fitting=True,
        iodine_ecp='def2-SVP 28-core-electron scalar ECP; other elements all-electron',charge=0,spin_2S=5,grid_level=3,scf_energy_tolerance_Eh=1e-8,max_scf_cycles=150,
        geometry='Same-molecule optimized spin-polarized GFN2-xTB geometry',spin_orbit_coupling='not included',excited_states='not calculated'),
        interpretation='Ground-state molecular electronic descriptors and harmonic modes. Neither Kohn-Sham gaps nor projected Mn d-Fock spans are emission energies or 10Dq. No bulk phonons, excited-state reorganization, Huang-Rhys factors or predicted radiative/nonradiative rates.')
    dump(OUT/'protocol.json',protocol);dump(OUT/'inputs.json',rows)
    dump(OUT/'preparation_manifest.json',dict(input_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in [SELECTED,DATA/'structures.csv',Path(__file__)]},
        output_sha256={str(p.relative_to(OUT)):sha256_file(p) for p in [OUT/'inputs.json',OUT/'protocol.json']+[OUT/r['structure_id']/'input.json' for r in rows]+[ROOT/r['xyz_path'] for r in rows]}))
    print(json.dumps([dict(structure_id=r['structure_id'],n_atoms=r['n_atoms'],formula=r['formula'],excluded=r['excluded_components_in_cell']) for r in rows],indent=2))


if __name__ == '__main__':main()
