"""B-class condition backfill: recover temperature / excitation / monitoring /
sample_state from each row's extracted context (notes ctx).

Conservative rules - a field is only filled when the context carries explicit
evidence (r.t./298K wording, lambda excitation patterns, solid/powder/crystal
state words). Every filled value is recorded with its evidence snippet in
04_models/audits/structure_property_review/B_condition_backfill.json and
replayed by apply_condition_backfill.py; empty fields are never guessed.
"""
import csv, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL = os.path.join(ROOT, '03_curated', 'collected')
MEAS = os.path.join(COL, 'measurements.csv')
OUT = os.path.join(ROOT, '04_models', 'audits', 'structure_property_review',
                   'B_condition_backfill.json')

RT = re.compile(r'\b(?:r\.?\s?t\.?|room\s*temp(?:erature)?|ambient(?:\s*air|\s*temperature)?|'
                r'298\s*K|室温|常[温温])\b', re.I)
TEMP_K = re.compile(r'(\d{2,3}(?:\.\d+)?)\s*K\b')
EXC = re.compile(r'(?:λ\s*(?:ex|exc|excitation)|excited?\s*(?:at|with|by)|'
                 r'excitation\s*(?:wavelength|of|at)?\s*(?:=|of|at)?|under)\s*'
                 r'(\d{2,3})\s*nm', re.I)
MON = re.compile(r'(?:λ\s*(?:em|emission)|monitor(?:ed|ing)?\s*(?:at|for)|emission\s*(?:at|of|band at))\s*'
                 r'(\d{2,3})\s*nm', re.I)
STATE = [('single_crystal', r'single[- ]?crystal'),
         ('powder', r'\bpowder(?:ed)?\b'),
         ('film', r'\b(?:thin )?film\b'),
         ('solution', r'\bsolution\b'),
         ('solid', r'\bsolid\b')]


def ctx_of(r):
    n = r.get('notes') or ''
    i = n.find('ctx:')
    return n[i + 4:] if i >= 0 else n


def main():
    rows = list(csv.DictReader(open(MEAS, newline='', encoding='utf-8-sig')))
    dec = {}
    for r in rows:
        if r['value_status'] not in ('reported', 'assigned'):
            continue
        ctx = ctx_of(r)
        if not ctx:
            continue
        fills = {}
        if not (r.get('temperature_value') or '').strip():
            m = TEMP_K.search(ctx)
            if m:
                fills['temperature'] = (m.group(1), 'K', f'ctx {m.group(0)}')
            elif RT.search(ctx):
                fills['temperature'] = ('298', 'K', 'ctx room-temperature wording')
        if not (r.get('excitation_nm') or '').strip() and r['property'] in (
                'emission_nm', 'plqy_pct', 'lifetime', 'fwhm_nm'):
            m = EXC.search(ctx)
            if m:
                fills['excitation_nm'] = (m.group(1), f'ctx {m.group(0)[:60]}')
        if not (r.get('monitoring_nm') or '').strip() and r['property'] == 'lifetime':
            m = MON.search(ctx)
            if m:
                fills['monitoring_nm'] = (m.group(1), f'ctx {m.group(0)[:60]}')
        if not (r.get('sample_state') or '').strip():
            for st, pat in STATE:
                if re.search(pat, ctx, re.I):
                    fills['sample_state'] = (st, f'ctx "{st}" wording')
                    break
        if fills:
            dec[r['measurement_id']] = fills
    json.dump({'_meta': {'note': 'ctx-evidence condition backfill; see apply_condition_backfill.py'},
               'measurements': dec}, open(OUT, 'w'), ensure_ascii=False, indent=1)
    from collections import Counter
    c = Counter(k for v in dec.values() for k in v)
    print(len(dec), 'rows with fills:', dict(c))


if __name__ == '__main__':
    main()
