"""Framework-neutral loading of the current whole-composition crystal dataset.

Copy is delivered as 03_features/crystal_ml/load_dataset.py; NumPy is required.
PyTorch / PyTorch Geometric are optional and only imported by to_pyg().
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
import zipfile

import numpy as np


def iter_graphs(root, split=None, tiers=('A','B')):
    """Yield (metadata, array_dict), opening one graph shard at a time.

    A/B are ordinary ordered radius graphs; C requires an explicit choice and
    occupancy/disorder-aware training. Metadata includes quality and provenance.
    No fitted feature transforms or label filling occurs in this loader.
    """
    root=Path(root)
    with (root/'structures.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['graph_status']=='built' and
              r['quality_tier'] in tiers and (split is None or r['default_split']==split)]
    archive=None;previous=None
    try:
        for row in rows:
            if row['graph_archive']!=previous:
                if archive:archive.close()
                archive=zipfile.ZipFile(root/row['graph_archive']);previous=row['graph_archive']
            with np.load(io.BytesIO(archive.read(row['graph_member'])),allow_pickle=False) as arrays:
                yield row,{key:arrays[key].copy() for key in arrays.files}
    finally:
        if archive:archive.close()


def to_pyg(graph):
    """Convert arrays to PyG Data; reconstruct vectors using cell and edge_shift.

    This is an input container, not a model that handles occupational disorder.
    Node/edge indices follow ASE i→j; message-passing conventions must match the
    model. Since the graph is bidirectional, both orientations are available.
    """
    import torch
    from torch_geometric.data import Data
    return Data(num_nodes=len(graph['z']),z=torch.as_tensor(graph['z'],dtype=torch.long),
        pos=torch.as_tensor(graph['pos'],dtype=torch.float32),
        frac=torch.as_tensor(graph['frac'],dtype=torch.float32),
        cell=torch.as_tensor(graph['cell'][None],dtype=torch.float32),
        pbc=torch.as_tensor(graph['pbc'][None],dtype=torch.bool),
        occupancy=torch.as_tensor(graph['occupancy'],dtype=torch.float32),
        edge_index=torch.as_tensor(graph['edge_index'],dtype=torch.long),
        edge_shift=torch.as_tensor(graph['edge_shift'],dtype=torch.long),
        edge_distance=torch.as_tensor(graph['edge_distance'],dtype=torch.float32),
        # Avoid PyG's automatic batch increments for attributes named '*index*'.
        asu_site=torch.as_tensor(graph['asu_index'],dtype=torch.long),
        disorder_group=torch.as_tensor(graph['disorder_group'],dtype=torch.long),
        disorder_assembly_id=torch.as_tensor(np.unique(graph['disorder_assembly'],return_inverse=True)[1],dtype=torch.long))
