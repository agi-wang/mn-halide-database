"""B-class geometry inference for CIFs without author bond tables.

gemmi reads each CIF (space-group name -> full symop set), we expand to a
supercell and count halide neighbours of every unique Mn site within a
covalent cutoff, deriving cn / mean Mn-X / geometry class.

Output: 01_structures/geom_inferred.csv (one row per Mn site) and a roll-up
onto structures.csv -> geom_status='inferred_coords' + v2 columns, applied
only to rows that lacked author geometry.
"""
import csv, os, sys
from collections import Counter, defaultdict

import numpy as np
import gemmi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRUCT = os.path.join(ROOT, '03_curated', 'collected', 'structures.csv')
OUT = os.path.join(ROOT, '01_structures', 'geom_inferred.csv')

COV = {"Mn": 1.61, "O": 0.66, "N": 0.71, "Cl": 1.02, "Br": 1.20, "I": 1.39,
       "C": 0.76, "S": 1.05, "P": 1.07, "F": 0.57, "H": 0.31}
BOND_TOL = 1.30
HAL = ("Cl", "Br", "I", "F")
LIG = HAL + ("O", "N")


def expand(st, rng=1):
    ops = list(st.spacegroup.operations()) if st.spacegroup else [gemmi.Op("x,y,z")]
    cell = st.cell
    atoms, centers, seen = [], [], set()
    pos_seen = set()
    for site in st.sites:
        el = site.element.name
        if el == 'H':
            continue
        for op in ops:
            f = np.array(op.apply_to_xyz(list(site.fract)), float) % 1.0
            if el == 'Mn' and site.label not in seen:
                seen.add(site.label)
                centers.append((site.label, f))
            # sites on special positions generate duplicate images of the
            # same atom - dedupe by rounded fractional position
            key = (site.label, tuple(np.round(f, 4)))
            if key in pos_seen:
                continue
            pos_seen.add(key)
            for i in range(-rng, rng + 1):
                for j in range(-rng, rng + 1):
                    for k in range(-rng, rng + 1):
                        pos = f + np.array([i, j, k])
                        p = cell.orthogonalize(gemmi.Fractional(*pos))
                        atoms.append((el, site.label, np.array([p.x, p.y, p.z])))
    return atoms, centers


def infer_sites(st):
    atoms, centers = expand(st)
    out = []
    for lab, cf in centers:
        c = st.cell.orthogonalize(gemmi.Fractional(*cf))
        cv = np.array([c.x, c.y, c.z])
        bonds = []
        for el, alab, pos in atoms:
            if el not in LIG:
                continue
            d = float(np.linalg.norm(pos - cv))
            if 0.05 < d <= (COV['Mn'] + COV.get(el, 1.0)) * BOND_TOL:
                bonds.append((el, d))
        hal = sorted(d for e, d in bonds if e in HAL)
        cn = len(hal)
        g = {4: 'tetrahedral', 6: 'octahedral',
             5: 'sq_pyramidal/trig_bipyr', 0: 'no_mn_x'}.get(cn, f'cn{cn}')
        out.append({'site_label': lab, 'status': 'inferred', 'cn': cn,
                    'geometry': g,
                    'mean_mn_x_A': f'{np.mean(hal):.3f}' if hal else '',
                    'n_bonds_total': len(bonds),
                    'ligand_hist': ';'.join(
                        f'{e}:{sum(1 for b in bonds if b[0] == e)}'
                        for e in LIG if any(b[0] == e for b in bonds))})
    return out


def main():
    st_rows = list(csv.DictReader(open(STRUCT, newline='', encoding='utf-8-sig')))
    # 'inferred_coords' is included so reruns redo earlier inference output
    todo = [r for r in st_rows if r.get('geom_status') in
            ('no_geom_bond', 'no_mn_bond', 'inferred_coords', '')]
    site_rows = []
    for r in todo:
        sid = r['structure_id']
        cif = os.path.join(ROOT, r.get('cif_path') or f'01_structures/cifs/{sid}.cif')
        if not os.path.exists(cif):
            site_rows.append({'structure_id': sid, 'site_label': '', 'status': 'no_cif'})
            continue
        try:
            st = gemmi.read_small_structure(cif)
        except Exception:
            # COD files sometimes carry appended non-CIF content after the
            # first block -> truncate at the first block's end and retry
            try:
                raw = open(cif, errors='replace').read()
                # strip embedded SHELX reflection/res files and extra data blocks
                first_block = raw.find('data_')
                second = raw.find('\ndata_', first_block + 5) if first_block >= 0 else -1
                cut = min((p for p in (second,
                                       raw.find('\n_shelx_hkl_file'),
                                       raw.find('\n_shelx_fab_file'),
                                       raw.find('\n_shelx_res_file'))
                          if p > 0), default=-1)
                text = raw[:cut] if cut > 0 else raw
                import tempfile
                with tempfile.NamedTemporaryFile('w', suffix='.cif', delete=False) as tf:
                    tf.write(text)
                    tmp = tf.name
                try:
                    st = gemmi.read_small_structure(tmp)
                finally:
                    os.unlink(tmp)
            except Exception as e:
                site_rows.append({'structure_id': sid, 'site_label': '',
                                  'status': f'parse_fail:{e}'})
                continue
        try:
            sites = infer_sites(st)
        except Exception as e:
            site_rows.append({'structure_id': sid, 'site_label': '',
                              'status': f'infer_fail:{e}'})
            continue
        if not sites:
            site_rows.append({'structure_id': sid, 'site_label': '', 'status': 'no_mn_site'})
            continue
        for s in sites:
            s['structure_id'] = sid
            site_rows.append(s)
    f = ['structure_id', 'site_label', 'status', 'cn', 'geometry',
         'mean_mn_x_A', 'n_bonds_total', 'ligand_hist']
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=f)
        w.writeheader()
        w.writerows(site_rows)

    by_s = defaultdict(list)
    for s in site_rows:
        if s['status'] == 'inferred':
            by_s[s['structure_id']].append(s)
    fields = list(st_rows[0])
    for col in ('geom_status', 'n_mn_sites_v2', 'mn_cn_set', 'mn_geometry_set',
                'n_halide_bonds', 'mean_mn_x_A'):
        if col not in fields:
            fields.append(col)
    n_upd = 0
    for r in st_rows:
        sites = by_s.get(r['structure_id'])
        if not sites:
            continue
        r['geom_status'] = 'inferred_coords'
        r['n_mn_sites_v2'] = str(len(sites))
        r['mn_cn_set'] = '/'.join(sorted({str(s['cn']) for s in sites}, key=int))
        r['mn_geometry_set'] = '/'.join(sorted({s['geometry'] for s in sites}))
        r['n_halide_bonds'] = str(sum(int(s['cn']) for s in sites))
        means = [float(s['mean_mn_x_A']) for s in sites if s['mean_mn_x_A']]
        r['mean_mn_x_A'] = f'{np.mean(means):.3f}' if means else ''
        n_upd += 1
    with open(STRUCT, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(st_rows)
    print(f'inferred sites {len(site_rows)} over {n_upd} structures;',
          Counter(s['status'] for s in site_rows))


if __name__ == '__main__':
    main()
