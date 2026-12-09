# /// script
# requires-python = ">=3.10"
# dependencies = ["gemmi==0.7.5"]
# ///
"""全元素 CIF 解析与建模特征。运行：uv run scripts/screen_cif_library.py

默认清点所有当前散 CIF 和 pool_unused_cifs.zip，内容去重后解析所有结构。
原始文件、性质表和冻结的精读决策均不改写。局域配位为距离启发式描述符。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import zipfile

try:
    import gemmi
except ImportError:
    sys.exit("请运行：uv run scripts/screen_cif_library.py")

from cif_sites import ELEMENTS, element_of_label
from fix_record_links import _parse_expr
from idem import atomic_write_text

ROOT = Path(__file__).resolve().parents[1]
HALIDES = {"F", "Cl", "Br", "I"}
CORE = {"emission_peak_nm", "fwhm_nm", "plqy_fraction", "lifetime_s"}
COVALENT_FACTOR = 1.25


def dump(path, value):
    atomic_write_text(str(path), json.dumps(value, ensure_ascii=False, indent=2,
                                           allow_nan=False) + "\n")


def tag(block, name):
    raw = block.find_value(name)
    return gemmi.cif.as_string(raw) if raw and raw not in ("?", ".") else ""


def number(raw):
    try:
        value = float(re.sub(r"\([^)]*\)", "", raw))
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def formula_counts(formula):
    text = formula.strip().strip("- ")
    return _parse_expr(text) or {}


def composition_key(formula):
    counts = formula_counts(formula)
    total = sum(counts.values())
    return tuple((el, str(Fraction(str(n / total)).limit_denominator(100000)))
                 for el, n in sorted(counts.items()) if n) if total else None


def geometry_key(st):
    atoms = sorted((s.element.name, round(s.occ, 5),
                    *(round(v % 1, 6) for v in s.fract)) for s in st.sites
                   if s.occ > 0 and all(math.isfinite(v) for v in s.fract))
    data = [tuple(round(v, 4) for v in st.cell.parameters),
            st.spacegroup.xhm() if st.spacegroup else "", atoms]
    return hashlib.sha256(repr(data).encode()).hexdigest()


def references(root):
    path = root / "03_curated/collected/verified_literature/dataset.json"
    if not path.exists():
        return {}, {}, {}, ""
    data = json.loads(path.read_text())
    by_material = {s["material_id"]: s for s in data["structures"]}
    formulas, geometries = defaultdict(list), defaultdict(list)
    for material in data["materials"]:
        source = by_material.get(material["material_id"])
        formula = source["formula_cif"] if source else material["formula_reported"]
        if material["source_id"] == "CC2024" and not source:
            formula = "C14H22Br4MnN4"
        key = composition_key(formula)
        if key:
            formulas[key].append(material["material_id"])
        if source:
            st = gemmi.read_small_structure(str(root / source["cif_path"]))
            geometries[geometry_key(st)].append(material["material_id"])
    return formulas, geometries, data, hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root, include_unused):
    paths = []
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in
                         {"_snapshot_extra", "_archives", "__pycache__", "node_modules"})
        paths.extend(Path(base) / f for f in files if f.lower().endswith(".cif"))
    paths.sort(key=lambda p: (not p.relative_to(root).as_posix().startswith(
        "01_structures/cifs/"), p.relative_to(root).as_posix()))
    groups, inodes = {}, {}
    for path in paths:
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if inode not in inodes:
            inodes[inode] = hashlib.sha256(path.read_bytes()).hexdigest()
        digest = inodes[inode]
        locator = path.relative_to(root).as_posix()
        groups.setdefault(digest, {"sha256": digest, "path": locator,
                                   "aliases": []})["aliases"].append(locator)
    archive_path = root / "00_raw/cod/pool_unused_cifs.zip"
    archived = 0
    if include_unused and archive_path.exists():
        with zipfile.ZipFile(archive_path) as archive:
            for info in sorted(archive.infolist(), key=lambda i: i.filename):
                if info.is_dir() or not info.filename.lower().endswith(".cif"):
                    continue
                blob = archive.read(info)
                digest = hashlib.sha256(blob).hexdigest()
                locator = archive_path.relative_to(root).as_posix() + "::" + info.filename
                groups.setdefault(digest, {"sha256": digest, "path": locator,
                                           "aliases": []})["aliases"].append(locator)
                archived += 1
    return list(groups.values()), len(paths), archived


def neighbor_environment(st, ns, center, radius):
    """对称位置 + 显式周期平移；保留小晶胞中同一原子的多个物理近邻。"""
    ref = tuple(v % 1 for v in center.fract)
    origin = st.cell.orthogonalize(gemmi.Fractional(*ref))
    reciprocal = st.cell.reciprocal()
    bounds = [radius * x for x in (reciprocal.a, reciprocal.b, reciprocal.c)]
    images, found = set(), {}
    for mark in ns.find_site_neighbors(center, min_dist=0.0, max_dist=radius):
        site = mark.to_site(st)
        if site.element.is_hydrogen or site.occ <= 0 or not math.isfinite(site.occ):
            continue
        if (center.disorder_group and site.disorder_group and
                abs(center.disorder_group) != abs(site.disorder_group)):
            continue
        fract = tuple(v % 1 for v in st.cell.fractionalize(mark.pos))
        image_key = (mark.atom_idx, *(round(v, 6) for v in fract))
        if image_key in images:
            continue
        images.add(image_key)
        ranges = [range(math.ceil(a - b - limit - 1e-8),
                        math.floor(a - b + limit + 1e-8) + 1)
                  for a, b, limit in zip(ref, fract, bounds)]
        for shift in itertools.product(*ranges):
            xyz = st.cell.orthogonalize(gemmi.Fractional(
                *(x + n for x, n in zip(fract, shift))))
            vector = (xyz.x - origin.x, xyz.y - origin.y, xyz.z - origin.z)
            dist = math.sqrt(sum(x*x for x in vector))
            if not 0.1 < dist <= radius + 1e-6:
                continue
            key = (site.element.name, *(round(v, 5) for v in vector))
            if key not in found or site.occ > found[key][0].occ:
                found[key] = (site, dist, vector)
    return sorted(found.values(), key=lambda x: x[1])


def local_descriptors(st, flags):
    heavy = [s for s in st.sites if not s.element.is_hydrogen and s.occ > 0]
    max_r = max((s.element.covalent_r for s in heavy), default=1.5)
    radius = max(4.0, 2 * max_r * COVALENT_FACTOR)
    ns = gemmi.NeighborSearch(st, radius).populate(include_h=False)
    by_element = defaultdict(list)
    metal_sites, all_cn, all_nearest, metal_cn = [], [], [], []
    for center in heavy:
        near = neighbor_environment(st, ns, center, radius)
        bonded = [(s, d, v) for s, d, v in near if
                  d <= COVALENT_FACTOR * (center.element.covalent_r + s.element.covalent_r)]
        cn = len(bonded)
        nearest = near[0][1] if near else None
        by_element[center.element.name].append((cn, nearest, center.occ))
        all_cn.append(cn)
        if nearest is not None:
            all_nearest.append(nearest)
        if not center.element.is_metal:
            continue
        site_flags = []
        if center.occ < .99 or center.disorder_group:
            site_flags.append("partial_or_disordered_metal")
        if any(s.occ < .99 or s.disorder_group for s, _, _ in bonded):
            site_flags.append("partial_or_disordered_neighbor")
        if any(abs(d - COVALENT_FACTOR * (center.element.covalent_r + s.element.covalent_r)) < .08
               for s, d, _ in near):
            site_flags.append("coordination_cutoff_sensitive")
        distances = [d for _, d, _ in bonded]
        angles = []
        if cn <= 12:
            for (_, da, a), (_, db, b) in itertools.combinations(bonded, 2):
                cosine = sum(x*y for x, y in zip(a, b)) / (da * db)
                angles.append(math.degrees(math.acos(max(-1., min(1., cosine)))))
        tau4 = (360 - sum(sorted(angles)[-2:])) / 141 if cn == 4 else None
        halides = sum(s.element.name in HALIDES for s, _, _ in bonded)
        metal_sites.append(dict(site=center.label, element=center.element.name,
            occupancy=center.occ, disorder_group=center.disorder_group,
            coordination_proxy=cn, halide_neighbors=halides,
            ligand_elements=dict(Counter(s.element.name for s, _, _ in bonded)),
            bond_lengths_A=[round(d, 5) for d in distances],
            angles_deg=[round(a, 4) for a in sorted(angles)],
            tau4=round(tau4, 5) if tau4 is not None else None,
            angle_variance_sum_over_5_deg2=(round(sum((a-109.4712206)**2 for a in angles)/5, 4)
                                           if cn == 4 else None),
            flags=site_flags))
        metal_cn.append(cn)
        flags.update(site_flags)
    summaries = {}
    for el, values in sorted(by_element.items()):
        weight = sum(v[2] for v in values)
        summaries[el] = dict(n_asu_sites=len(values),
            mean_coordination_proxy=round(sum(cn*w for cn, _, w in values)/weight, 5),
            coordination_histogram=dict(sorted(Counter(cn for cn, _, _ in values).items())))
    return dict(metal_sites=metal_sites, local_by_element=summaries,
                coordination_histogram=dict(sorted(Counter(all_cn).items())),
                metal_coordination_histogram=dict(sorted(Counter(metal_cn).items())),
                mean_coordination_proxy=statistics.mean(all_cn) if all_cn else None,
                mean_metal_coordination_proxy=statistics.mean(metal_cn) if metal_cn else None,
                mean_nearest_heavy_distance_A=statistics.mean(all_nearest) if all_nearest else None,
                min_nearest_heavy_distance_A=min(all_nearest) if all_nearest else None)


def analyze(block, formula_refs, geometry_refs):
    st = gemmi.make_small_structure_from_block(block)
    flags = set()
    for site in st.sites:
        if site.element.name == "X":
            inferred = element_of_label(site.label)
            if inferred in ELEMENTS:
                site.element = gemmi.Element(inferred)
                flags.add("element_inferred_from_label")
    formula = tag(block, "_chemical_formula_sum")
    row = dict(block=block.name, formula=formula,
        doi=tag(block, "_journal_paper_doi"),
        ccdc=tag(block, "_database_code_depnum_ccdc_archive"),
        diffraction_temperature_raw=tag(block, "_diffrn_ambient_temperature") or
                                     tag(block, "_cell_measurement_temperature"),
        n_atom_sites_asu=len(st.sites), n_elements=0, elements=[], metals=[],
        composition={}, composition_source=None, metal_sites=[], local_by_element={},
        formula_matches=formula_refs.get(composition_key(formula), []),
        verified_geometry_matches=[], geometry_key=None, flags=[])
    row['diffraction_temperature_K'] = number(row['diffraction_temperature_raw'])
    declared = formula_counts(formula)
    finite_sites = [s for s in st.sites if s.occ > 0 and math.isfinite(s.occ)
                    and all(math.isfinite(v) for v in s.fract)]
    heavy = [s for s in finite_sites if not s.element.is_hydrogen]
    if len(finite_sites) != len([s for s in st.sites if s.occ > 0]):
        flags.add('incomplete_atomic_coordinates')
    if any(s.element.name == 'X' for s in st.sites):
        flags.add('unknown_atom_types')
    if any(not 0 <= s.occ <= 1.01 for s in st.sites):
        flags.add('invalid_occupancy')
    if any(s.occ < .99 or s.disorder_group for s in st.sites):
        flags.add('disorder_or_partial_occupancy')
    valid_geometry = bool(heavy) and len(finite_sites) == len([s for s in st.sites if s.occ > 0]) and not any(s.element.name == 'X' for s in heavy)
    valid_cell = st.cell.is_crystal() and math.isfinite(st.cell.volume) and st.cell.volume > 0
    if not valid_cell:
        flags.add('missing_or_invalid_cell')
    if st.spacegroup is None:
        flags.add('unresolved_space_group')
    if valid_cell:
        row.update(dict(zip(['a_A','b_A','c_A','alpha_deg','beta_deg','gamma_deg'], st.cell.parameters)))
        row['volume_A3'] = st.cell.volume
    if st.spacegroup:
        row.update(space_group=st.spacegroup.xhm(), space_group_number=st.spacegroup.number,
                   crystal_system=st.spacegroup.crystal_system_str(),
                   centrosymmetric=st.spacegroup.is_centrosymmetric())
    counts = declared.copy()
    if declared:
        row['composition_source'] = 'CIF_formula_sum'
    if valid_geometry and valid_cell and st.spacegroup:
        full = st.get_all_unit_cell_sites()
        occupied = Counter()
        for site in full:
            if site.occ > 0 and site.element.name != 'X':
                occupied[site.element.name] += site.occ
        row['occupied_atoms_per_cell'] = sum(occupied.values())
        row['n_expanded_atom_sites'] = len(full)
        if not counts:
            counts = dict(occupied)
            row['composition_source'] = 'symmetry_expanded_occupied_atoms'
        declared_elements = set(declared) - {'H', 'D'}
        atom_elements = {s.element.name for s in heavy}
        if declared_elements and declared_elements != atom_elements:
            flags.add('formula_atom_element_mismatch')
        row['geometry_key'] = geometry_key(st)
        row['verified_geometry_matches'] = geometry_refs.get(row['geometry_key'], [])
        row.update(local_descriptors(st, flags))
        mass = sum(gemmi.Element(el).weight*n for el, n in occupied.items())
        row['density_atoms_g_cm3'] = mass*1.6605390666/st.cell.volume
        row['volume_per_occupied_atom_A3'] = st.cell.volume/sum(occupied.values()) if occupied else None
    else:
        flags.add('local_geometry_unavailable')
    counts = {el: n for el, n in counts.items() if n > 0 and el in ELEMENTS}
    total = sum(counts.values())
    row['elements'] = sorted(counts, key=lambda el: gemmi.Element(el).atomic_number)
    row['metals'] = [el for el in row['elements'] if gemmi.Element(el).is_metal]
    row['n_elements'] = len(counts)
    row['composition'] = counts
    row['element_fractions'] = {el: n/total for el, n in sorted(counts.items())} if total else {}
    if not total:
        flags.add('composition_unavailable')
    if total:
        row['mean_atomic_number'] = sum(gemmi.Element(el).atomic_number*n for el, n in counts.items())/total
        row['mean_atomic_mass'] = sum(gemmi.Element(el).weight*n for el, n in counts.items())/total
        row['metal_atomic_fraction'] = sum(counts[el] for el in row['metals'])/total
        row['halide_atomic_fraction'] = sum(n for el,n in counts.items() if el in HALIDES)/total
    row['chemical_family'] = ('含碳晶体' if 'C' in counts else '无碳晶体')
    row['metal_family'] = ('无金属' if not row['metals'] else '单金属' if len(row['metals']) == 1 else '多金属')
    density_reported = number(tag(block, '_exptl_crystal_density_diffrn'))
    z = number(tag(block, '_cell_formula_units_Z'))
    density_formula = None
    if declared and valid_cell and z and z > 0:
        mass = sum(gemmi.Element(el).weight*n for el,n in declared.items() if el in ELEMENTS)
        density_formula = mass*z*1.6605390666/st.cell.volume
    row['density_reported_g_cm3'] = density_reported
    row['density_formula_g_cm3'] = density_formula
    row['density_g_cm3'] = density_formula or row.get('density_atoms_g_cm3')
    row['density_source'] = ('formula_weight_times_Z' if density_formula else
                             'symmetry_expanded_occupied_atoms' if row.get('density_atoms_g_cm3') else None)
    if density_reported and row['density_g_cm3']:
        if abs(row['density_g_cm3']/density_reported-1) > .05:
            flags.add('density_disagrees_with_reported_over_5pct')
    if density_formula and row.get('density_atoms_g_cm3'):
        if abs(row['density_atoms_g_cm3']/density_formula-1) > .05:
            flags.add('formula_and_atom_density_differ_over_5pct')
    if row['density_g_cm3'] and not .1 < row['density_g_cm3'] < 30:
        flags.add('density_outlier_requires_review')
    row['quality'] = ('geometry_unavailable' if 'local_geometry_unavailable' in flags else
                      'review' if flags else 'parsed')
    row['flags'] = sorted(flags)
    return row


def parse_document(text):
    try:
        return gemmi.cif.read_string(text), None
    except (ValueError, RuntimeError) as exc:
        # 可恢复的尾随 SHELX 辅助数据：仅截去辅助字段，原文件始终保留。
        cuts = [m.start() for m in re.finditer(r'(?m)^_(?:shelx_hkl_file|shelx_res_file|shelx_fab_file)\b',text)]
        for cut in sorted(cuts, reverse=True):
            try:
                doc = gemmi.cif.read_string(text[:cut])
                if any(len(b.find_values('_atom_site_fract_x')) for b in doc):
                    return doc, str(exc)
            except (ValueError, RuntimeError):
                pass
        raise


def init_worker(root, formula_refs, geometry_refs, include_archive):
    global WORK_ROOT, FORMULA_REFS, GEOMETRY_REFS, WORK_ARCHIVE
    WORK_ROOT = Path(root)
    FORMULA_REFS, GEOMETRY_REFS = formula_refs, geometry_refs
    WORK_ARCHIVE = zipfile.ZipFile(WORK_ROOT/'00_raw/cod/pool_unused_cifs.zip') if include_archive else None


def process_input(item):
    results=[]
    try:
        text = (WORK_ARCHIVE.read(item['path'].split('::',1)[1]).decode('utf-8',errors='replace')
                if '::' in item['path'] else (WORK_ROOT/item['path']).read_text(encoding='utf-8',errors='replace'))
        doc,recovered=parse_document(text)
        blocks=[b for b in doc if len(b.find_values('_atom_site_fract_x'))]
        if not blocks:raise ValueError('no fractional-coordinate atom block')
        for block in blocks:
            try:
                row=analyze(block,FORMULA_REFS,GEOMETRY_REFS)
                if recovered:
                    row['parse_recovery_error']=recovered
                    row['flags']=sorted(set(row['flags'])|{'trailing_auxiliary_CIF_data_removed_for_parsing'})
                    if row['quality']=='parsed':row['quality']='review'
            except Exception as exc:
                row=dict(block=block.name,quality='parse_error',error=str(exc),flags=['parse_error'])
            results.append({**item,**row})
    except Exception as exc:
        results.append({**item,'quality':'parse_error','error':str(exc),'flags':['parse_error']})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--no-unused-zip', action='store_true')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--labels-only', action='store_true',help='复用已解析且逐内容/路径一致的 CIF 几何，只更新审核标签')
    parser.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1))
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root/'05_deliverables/cif_screen').resolve()
    print('清点所有 CIF，按 SHA256 去重……', flush=True)
    inputs, loose, archived = inventory(root, not args.no_unused_zip)
    formula_refs, geometry_refs, reviewed, ref_hash = references(root)
    fp = [inputs, ref_hash, gemmi.__version__, not args.no_unused_zip]
    for name in [Path(__file__).name,'cif_sites.py','fix_record_links.py','idem.py']:
        fp.append(hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest())
    for path in [root/'03_curated/collected/measurements.csv',root/'03_curated/collected/structures.csv',
                 root/'03_curated/collected/reviewed_structure_properties.csv',
                 root/'04_models/audits/structure_property_review/summary.json']:
        if path.exists():fp.append(hashlib.sha256(path.read_bytes()).hexdigest())
    fingerprint = hashlib.sha256(repr(fp).encode()).hexdigest()
    expected = [output/name for name in ['all_cifs.json','modeling_features.jsonl','feature_schema.json','REPORT.md']]
    if not args.force and (output/'summary.json').exists() and all(p.exists() for p in expected):
        old = json.loads((output/'summary.json').read_text())
        if old.get('input_fingerprint') == fingerprint and all(hashlib.sha256((output/n).read_bytes()).hexdigest()==h for n,h in old.get('output_sha256',{}).items()):
            print('输入及输出未变，跳过。',flush=True);return
    print(f'散文件 {loose}；冷归档 {archived}；内容去重后 {len(inputs)}。', flush=True)
    rows=[]
    if args.labels_only:
        rows=json.loads((output/'all_cifs.json').read_text())
        cached={r['sha256']:sorted(r['aliases']) for r in rows}
        current={r['sha256']:sorted(r['aliases']) for r in inputs}
        old=json.loads((output/'summary.json').read_text())
        if set(cached)!=set(current) or old['gemmi_version']!=gemmi.__version__ or old['method']['covalent_radius_factor']!=COVALENT_FACTOR:
            raise SystemExit('CIF 内容或几何参数变化，请执行全量解析。')
        locators={r['sha256']:r for r in inputs}
        for row in rows:
            row.update(locators[row['sha256']])
        print('CIF 内容、Gemmi 版本与接触半径一致；复用几何，更新路径与标签。',flush=True)
    else:
        with ProcessPoolExecutor(max_workers=max(1,args.workers),initializer=init_worker,
                                 initargs=(str(root),formula_refs,geometry_refs,bool(archived))) as pool:
            for index,result in enumerate(pool.map(process_input,inputs,chunksize=16),1):
                rows.extend(result)
                if index%500==0 or index==len(inputs):print(f'已处理 {index}/{len(inputs)}',flush=True)
    import csv
    legacy=[]
    mp=root/'03_curated/collected/measurements.csv'
    if mp.exists():
        with mp.open(encoding='utf-8-sig') as f:legacy=list(csv.DictReader(f))
    by_sid=defaultdict(list)
    for r in legacy:
        if r.get('value_status')=='assigned' and r.get('structure_id'):
            by_sid[r['structure_id']].append(r)
    registry_by_path={}
    with (root/'03_curated/collected/structures.csv').open(encoding='utf-8-sig') as f:
        for record in csv.DictReader(f):
            registry_by_path.setdefault(record['cif_path'],set()).add(record['structure_id'])
    target_by_sid=defaultdict(list)
    target_path=root/'03_curated/collected/reviewed_structure_properties.csv'
    if target_path.exists():
        with target_path.open(encoding='utf-8-sig') as f:
            for record in csv.DictReader(f):
                target_by_sid[record['structure_id']].append(record)
    audit_path=root/'04_models/audits/structure_property_review/summary.json'
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else {}
    all_elements=sorted({el for r in rows for el in r.get('elements',[])},key=lambda e:gemmi.Element(e).atomic_number)
    numeric=['a_A','b_A','c_A','alpha_deg','beta_deg','gamma_deg','volume_A3',
             'n_atom_sites_asu','n_elements','occupied_atoms_per_cell','density_g_cm3',
             'volume_per_occupied_atom_A3','mean_atomic_number','mean_atomic_mass',
             'metal_atomic_fraction','halide_atomic_fraction','mean_coordination_proxy',
             'mean_metal_coordination_proxy','mean_nearest_heavy_distance_A',
             'min_nearest_heavy_distance_A','space_group_number','diffraction_temperature_K']
    models=[]; geometry_groups={}
    for row in rows:
        sids={Path(a).stem for a in row['aliases'] if a.startswith('01_structures/cifs/')}
        for alias in row['aliases']:
            sids.update(registry_by_path.get(alias,set()))
        old_records=[m for sid in sorted(sids) for m in by_sid.get(sid,[])]
        row['legacy_assigned_properties']=dict(Counter(m['property'] for m in old_records))
        mids=row.get('verified_geometry_matches',[])
        verified=[m for m in reviewed.get('records',[]) if m['material_id'] in mids and m['property'] in CORE and m['value_kind']=='reported_measurement'] if reviewed else []
        row['verified_optical_record_ids']=[m['record_id'] for m in verified]
        targets={r['measurement_id']:r for sid in sids for r in target_by_sid.get(sid,[])}
        row['reviewed_target_record_ids']=sorted(targets)
        target_values=[]
        for mid,r in sorted(targets.items()):
            target_values.append(dict(measurement_id=mid,property=r['property'],value=float(r['value_si']),unit=r['unit_si'],
                condition_id=r['cond_id'],phase=r['sp_phase'],sample_state=r.get('sample_state') or None,
                temperature_K=number(r.get('temperature_value')),temperature_text=r.get('temperature_text') or None,
                excitation_nm=number(r.get('excitation_nm')),monitoring_nm=number(r.get('monitoring_nm')),
                emission_assignment=r.get('emission_assignment') or None,
                doi=r['sp_source_doi'],source_file=r['source_file'],pdf_page=r['page'],
                evidence_quote=r.get('sp_evidence_quote') or r.get('rt_evidence_quote'),review_note=r['sp_review_note']))
        key=row.get('geometry_key') or row['sha256']+':'+row.get('block','')
        if key in geometry_groups:
            model=geometry_groups[key]
            model['source_paths']=sorted(set(model['source_paths']+row['aliases']))
            model['source_sha256']=sorted(set(model['source_sha256']+[row['sha256']]))
            model['verified_optical_record_ids']=sorted(set(model['verified_optical_record_ids']+row['verified_optical_record_ids']))
            model['reviewed_target_record_ids']=sorted(set(model['reviewed_target_record_ids']+row['reviewed_target_record_ids']))
            combined={r['measurement_id']:r for r in (model['target_values'] or [])+target_values}
            model['target_values']=list(combined.values()) or None
            continue
        model=dict(structure_key=key,path=row['path'],block=row.get('block',''),formula=row.get('formula',''),
                   elements=row.get('elements',[]),metals=row.get('metals',[]),quality=row['quality'],flags=row['flags'],
                   source_paths=row['aliases'].copy(),source_sha256=[row['sha256']],
                   legacy_assigned_properties=row['legacy_assigned_properties'],
                   verified_optical_record_ids=row['verified_optical_record_ids'].copy(),
                   reviewed_target_record_ids=row['reviewed_target_record_ids'].copy(),target_values=target_values or None)
        model.update({name:row.get(name) for name in numeric})
        model.update({'x_'+el:row.get('element_fractions',{}).get(el,0.) if row.get('composition') else None for el in all_elements})
        geometry_groups[key]=model;models.append(model)
    quality=Counter(r['quality'] for r in rows)
    summary=dict(input_fingerprint=fingerprint,gemmi_version=gemmi.__version__,scope='all_elements_all_current_CIFs',
        loose_cif_paths=loose,archived_cif_members=archived,unique_file_contents=len(inputs),structure_records=len(rows),
        modeling_rows=len(models),quality_counts=dict(quality),elements=all_elements,
        main_library_records=sum(any(a.startswith('01_structures/cifs/') for a in r['aliases']) for r in rows),
        element_structure_counts=dict(Counter(el for r in rows for el in r.get('elements',[]))),
        metal_structure_counts=dict(Counter(el for r in rows for el in r.get('metals',[]))),
        flags=dict(Counter(f for r in rows for f in r['flags'])),
        legacy_status_counts=dict(Counter(r.get('value_status','') for r in legacy)),
        legacy_assigned_rows=sum(r.get('value_status')=='assigned' for r in legacy),
        legacy_structure_linked_assigned_rows=sum(len(x) for x in by_sid.values()),
        legacy_linked_structure_ids=len(by_sid),
        reviewed_optical_records=sum(r['property'] in CORE and r['value_kind']=='reported_measurement' for r in reviewed.get('records',[])) if reviewed else 0,
        verified_geometry_linked_model_rows=sum(bool(r['verified_optical_record_ids']) for r in models),
        reviewed_target_model_rows=sum(bool(r['reviewed_target_record_ids']) for r in models),
        reviewed_target_observations=len({mid for r in models for mid in r['reviewed_target_record_ids']}),
        structure_property_review={k:v for k,v in audit.items() if k!='structure_reviews'},
        method=dict(covalent_radius_factor=COVALENT_FACTOR,partial_occupancy='retained_and_flagged',
                    disorder_groups='center/neighbor with different absolute nonzero disorder groups are not combined; flagged for review',
                    periodic_images='symmetry images plus explicit lattice translations within the local radius',
                    deduplication='SHA256 then same-setting cell/element/occupancy/coordinate hash; not a complete polymorph-equivalence test',
                    labels='target_values contain only eligible reviewed observations, with separate conditions, phase and source evidence; other links are metadata; null means no reviewed target',
                    exclusions='historical snapshots, original transfer archives and hidden/cache directories; no chemical-element exclusion'))
    output.mkdir(parents=True,exist_ok=True)
    dump(output/'all_cifs.json',rows)
    atomic_write_text(str(output/'modeling_features.jsonl'),''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in models))
    dump(output/'feature_schema.json',dict(numeric_features=numeric,composition_features=['x_'+el for el in all_elements],
         missing_values='null; never imputed by this script',units={name:('u' if name=='mean_atomic_mass' else 'Å' if name.endswith('_A') else 'Å³' if name.endswith('_A3') else 'g/cm³' if name.endswith('_g_cm3') else 'degrees' if name.endswith('_deg') else 'K' if name.endswith('_K') else 'count or dimensionless') for name in numeric},
         interpretation='local coordination is a 1.25×covalent-radius contact proxy, not validated chemical bonding or oxidation state; space group number is categorical'))
    report=['# 全体系 CIF 数据解析','',f'内容去重后 {len(inputs)} 份 CIF，{len(rows)} 个结构记录，进一步按相同设置/坐标分组后 {len(models)} 行建模输入。',
            '',f'质量统计：{dict(quality)}。全体元素均保留；局部描述符覆盖所有非氢位点，并单列全部金属位点。',
            '', '数据：all_cifs.json；建模输入：modeling_features.jsonl；字段说明：feature_schema.json。可视化报告由 python3 scripts/build_cif_analysis_report.py 生成。',
            '', '化学组成、晶胞、密度与距离描述符可以用于无监督分析和表征学习。监督模型仍需逐材料、晶型、条件核实目标；target_values 保留 null。解析器只读输入；性质目标仅接入逐条件审核表，保留原文与条件。','']
    atomic_write_text(str(output/'REPORT.md'),'\n'.join(report))
    # 原锰专项候选文件由全体系特征替换，避免保留过期筛选结果。
    (output/'candidates.json').unlink(missing_ok=True)
    summary['output_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in expected}
    dump(output/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ['structure_records','modeling_rows','quality_counts','metal_structure_counts']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
