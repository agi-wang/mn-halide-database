#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Apply the canonical emission_nm/ridge baseline to library structures
WITHOUT measured emission values.

Same feature assembly as train_canonical_baseline.prepare(): per-CIF features
from 05_deliverables/cif_screen + Mn-site aggregates from all_cifs.json.
Unknown measurement conditions (temperature/excitation/sample form) stay NaN
and go through the model's median imputer + 'unknown' category.

Output: 04_models/emission_predictions_library.csv
  prediction + leave-paper-out MAE band (26.76 nm) and conservative
  applicability flags. Predictions are NOT experimental values.
"""
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train_canonical_baseline import MN_FEATURES, numeric, weighted_mean

ROOT = Path(__file__).resolve().parents[1]
SCREEN = ROOT / '05_deliverables/cif_screen'
BUNDLE = ROOT / '04_models/canonical_baseline/baseline_models.joblib'
OUT = ROOT / '04_models/emission_predictions_library.csv'
RESULTS = ROOT / '04_models/canonical_baseline/results.json'
PAPER_MAE = 26.76  # leave-paper-out MAE of the ridge model (validated)


def main():
    models = joblib.load(BUNDLE)
    model = models['models']['emission_nm/ridge']
    num = list(models['numeric_features'])
    cats = list(models['categorical_features'])

    registry = {r['structure_id']: r for r in
                csv.DictReader((ROOT / '03_curated/collected/structures.csv').open())}
    features = [json.loads(l) for l in
                (SCREEN / 'modeling_features.jsonl').read_text().splitlines()]
    by_path = {p: r for r in features for p in r['source_paths']}
    raw = json.loads((SCREEN / 'all_cifs.json').read_text())
    raw_by_key = {r.get('geometry_key'): r for r in raw if r.get('geometry_key')}

    labeled = {s for s, r in registry.items()
               if str(r.get('cif_path', '')) and by_path.get(str(r['cif_path']))}
    measured_sids = {m for m in
                     pd.read_csv('03_curated/collected/measurements.csv',
                                 dtype=str, keep_default_na=False)
                     .structure_id if m}
    rows = []
    skipped = {'not_in_library': 0, 'no_geometry': 0, 'no_mn_site': 0}
    for sid, rec in registry.items():
        cif = str(rec.get('cif_path', ''))
        feat = by_path.get(cif)
        if feat is None:
            skipped['not_in_library'] += 1
            continue
        raw_rec = raw_by_key.get(feat.get('structure_key'))
        if raw_rec is None:
            skipped['no_geometry'] += 1
            continue
        sites = [s for s in raw_rec.get('metal_sites', []) if s['element'] == 'Mn']
        if not sites:
            skipped['no_mn_site'] += 1
            continue
        values = {k: numeric(feat.get(k)) for k in num}
        occ = np.array([s['occupancy'] for s in sites], float)
        values['mn_asu_sites'] = len(sites)
        values['mn_contact_mean'] = weighted_mean(
            [s['coordination_proxy'] for s in sites], occ)
        values['mn_contact_max'] = max(s['coordination_proxy'] for s in sites)
        total = sum(s['coordination_proxy'] * s['occupancy'] for s in sites)
        values['mn_halide_fraction'] = (sum(s['halide_neighbors'] * s['occupancy']
                                          for s in sites) / total if total else np.nan)
        distances = [d for s in sites for d in s['bond_lengths_A']]
        dw = [s['occupancy'] for s in sites for d in s['bond_lengths_A']]
        values['mn_distance_mean_A'] = weighted_mean(distances, dw)
        if distances:
            values['mn_distance_sd_A'] = np.sqrt(weighted_mean(
                (np.array(distances) - values['mn_distance_mean_A']) ** 2, dw))
        for key, out in [('tau4', 'mn_tau4_mean'),
                         ('angle_variance_sum_over_5_deg2', 'mn_angle_variance_mean')]:
            valid = [s for s in sites if s.get(key) is not None]
            values[out] = weighted_mean([s[key] for s in valid],
                                        [s['occupancy'] for s in valid])
        values['optical_temperature_K'] = np.nan
        values['excitation_nm'] = np.nan
        values['space_group_category'] = str(feat.get('space_group_number') or 'unknown')
        values['optical_temperature_status'] = 'unknown'
        values['sample_form'] = 'unknown'
        rows.append(dict(structure_id=sid, structure_key=feat['structure_key'],
                         quality=feat.get('quality', ''), formula=feat.get('formula', ''),
                         cif_path=cif, compound_id=rec.get('compound_id', ''),
                         has_measured_emission=sid in measured_sids, **values))

    frame = pd.DataFrame(rows)
    pred = model.predict(frame[num + cats])
    frame['predicted_emission_nm'] = pred
    frame['predicted_emission_lo_nm'] = pred - PAPER_MAE
    frame['predicted_emission_hi_nm'] = pred + PAPER_MAE
    # applicability flags: green window proximity + measured overlap
    in_window = (pred >= 500) & (pred < 550)
    frame['green_window_500_550'] = in_window
    frame['prediction_status'] = 'predicted_baseline'
    out = frame[['structure_id', 'structure_key', 'compound_id', 'formula',
                 'quality', 'has_measured_emission', 'predicted_emission_nm',
                 'predicted_emission_lo_nm', 'predicted_emission_hi_nm',
                 'green_window_500_550', 'cif_path', 'prediction_status']]
    out = out.sort_values('predicted_emission_nm')
    out.to_csv(OUT, index=False)
    print(json.dumps(dict(
        structures_total=len(registry), features_available=len(features),
        predicted=len(frame), skipped=skipped,
        measured_emission_overlap=int(frame['has_measured_emission'].sum()),
        green_window_hits=int(in_window.sum()),
        model='emission_nm/ridge', paper_mae_nm=PAPER_MAE,
        output=str(OUT)), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
