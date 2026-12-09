#!/usr/bin/env python3
"""Reuse the uniform seven-molecule runner for the two fluorinated pairs."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from ase.io import read, write

from build_research_matrix import ROOT, dump
from idem import sha256_file
import run_seven_crystal_physics as engine

OUT = ROOT / '04_models/green_pair_physics'
OLD = ROOT / '04_models/seven_crystal_physics'
DESIGN = ROOT / '04_models/green_screen'
IDS = ['GREEN-06', 'GREEN-13']


def prepare():
    OUT.mkdir(exist_ok=True)
    protocol = OLD / 'protocol.json'
    target = OUT / 'protocol.json'
    if target.exists() and sha256_file(target) != sha256_file(protocol):
        raise ValueError('Existing protocol differs from the verified mother calculations')
    if not target.exists(): shutil.copy2(protocol, target)
    candidates = pd.read_csv(DESIGN / 'candidates.csv', dtype=str, keep_default_na=False).set_index('candidate_id')
    inputs = []
    for cid in IDS:
        row = candidates.loc[cid]; sid = row.parent_structure_id
        mother = OLD / sid
        for name in ['xtb.json', 'dft.json']:
            stage = json.loads((mother / name).read_text())
            if stage['status'] != 'completed': raise ValueError('Incomplete mother ' + sid)
            for path, digest in stage['input_sha256'].items():
                if sha256_file(ROOT / path) != digest: raise ValueError('Changed mother input ' + path)
            for path, digest in stage['output_sha256'].items():
                if sha256_file(mother / path) != digest: raise ValueError('Changed mother output ' + path)
        edits = json.loads(row.edits_json)
        if len(edits) != 1 or edits[0]['from_element'] != 'H' or edits[0]['to_element'] != 'F':
            raise ValueError('Expected exactly one H to F edit')
        edit = edits[0]; i = edit['atom_index']; c = edit['bonded_carbon_index']
        atoms = read(mother / 'xtb_optimized.xyz')
        vector = atoms.positions[i] - atoms.positions[c]
        atoms[i].symbol = 'F'
        atoms.positions[i] = atoms.positions[c] + vector / np.linalg.norm(vector) * 1.35
        sources = [protocol, Path(engine.__file__), Path(__file__), DESIGN / 'manifest.json',
                   DESIGN / 'candidates.csv', DESIGN / row.xyz_path, mother / 'input.json',
                   mother / 'xtb.json', mother / 'dft.json', mother / 'xtb_optimized.xyz']
        for suffix, start in [('', atoms), ('-CIFSTART', read(DESIGN / row.xyz_path))]:
            calc_id = cid + suffix; directory = OUT / calc_id
            directory.mkdir(exist_ok=True)
            meta = dict(calculation_id=calc_id, candidate_id=cid, parent_structure_id=sid,
                starting_geometry='source_CIF_derived_design' if suffix else 'substitution_on_optimized_parent',
                atom_edit=edit, n_atoms=len(start), charge=0, multiplicity=6,
                scope='Isolated complete molecule, no periodic cell, no optical prediction.',
                legacy_input_filename='crystal_molecule.xyz is the reused runner input name; candidate is not a crystal.',
                input_sha256={str(p.relative_to(ROOT)):sha256_file(p) for p in sources})
            p = directory / 'input.json'
            if p.exists() and json.loads(p.read_text()) != meta: raise ValueError('Input changed: ' + calc_id)
            if not p.exists():
                write(directory / 'crystal_molecule.xyz', start)
                dump(p, meta)
            inputs.append(meta)
    dump(OUT / 'inputs.json', inputs)
    print('Prepared two main and two initialization-sensitivity molecules; mother results verified and reused.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calculation_id', nargs='?')
    parser.add_argument('--stage', choices=['prepare','xtb','dft','all'], default='prepare')
    args = parser.parse_args()
    if args.stage == 'prepare': prepare(); return
    valid = set(IDS + [s + '-CIFSTART' for s in IDS])
    if args.calculation_id not in valid: raise ValueError('Only new candidate directories are writable')
    engine.OUT = OUT
    try:
        if args.stage in ['xtb','all']: engine.run_xtb(args.calculation_id)
        if args.stage in ['dft','all']:
            x = json.loads((OUT / args.calculation_id / 'xtb.json').read_text())
            if x['significant_imaginary_count']: raise ValueError('Resolve significant imaginary mode before DFT')
            engine.run_dft(args.calculation_id)
    except Exception as error:
        dump(OUT / args.calculation_id / (args.stage + '_failure.json'),
             dict(status='failed', error=repr(error), wrapper_sha256=sha256_file(__file__)))
        raise


if __name__ == '__main__': main()
