"""扩展 canonical 监督表构建器。

输入：collected/measurements.csv 中 sp_target_eligible='1' 的行
（= verified_exact 结构链接 + 核心光学性质 + reported + 引文验证 + 数值可见）。
流程：
1. 按 (structure, property, value_si, 基准论文 stem, 测量条件) 去重——
   同一论文的 -main/-main1/(1) 重复文件不产生重复观察；不同条件观察保留。
2. 逐论文扫通道标记指派 emission_channel：
   mn = Mn2+ d-d (4T1->6A1 等) 本体发光；ste = 自陷激子宽带；
   ligand = 配体/阳离子中心；mixed = 双带共存；unresolved = 无证据。
   通道判定只认论文自身文本，绝不按波长阈值分。
3. 输出 reviewed_structure_properties_expanded.csv + decisions + summary。
"""
import csv
import json
import os
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COL = os.path.join(ROOT, '03_curated', 'collected')
TXT = os.path.join(ROOT, '02_extracted', 'pdf_text')
OUT_DIR = os.path.join(ROOT, '04_models', 'audits', 'channel_refinement_expanded')
TARGET = os.path.join(COL, 'reviewed_structure_properties_expanded.csv')

COND_KEYS = ('temperature_value', 'excitation_nm', 'monitoring_nm',
             'sample_state', 'atmosphere', 'solvent', 'concentration', 'lifetime_component')
CORE = {'emission_nm', 'plqy_pct', 'lifetime', 'fwhm_nm'}

RE_MN = re.compile(r'4T1|6A1|d-d transition|d–d|d5 configuration|tetrahedral Mn|MnBr4|MnCl4|'
                   r'Mn2\+ (?:ion )?emission|manganese emission|\[MnX4\]|spin-forbidden', re.I)
RE_STE = re.compile(r'self[- ]?trapped? exciton|\bSTE\b|self[- ]?trapping|large Stokes shift.{0,80}self', re.I)
RE_LIG = re.compile(r'ligand[- ]?cent|ligand emission|organic cation emission|cation-centered|'
                    r'cationic? fluorophore|ligand-based emission', re.I)


_ALL_STEMS = None


def stem(path):
    return os.path.splitext(os.path.basename(path))[0]


def all_stems():
    global _ALL_STEMS
    if _ALL_STEMS is None:
        _ALL_STEMS = {os.path.splitext(f)[0] for f in os.listdir(TXT)}
    return _ALL_STEMS


def base_stem(path):
    """归并同一论文的重复下载：剥掉 ' (1)' 或尾数，只要剥完仍是语料中的文件。
    DOI 命名文件（10.xxxx@...）的尾数属 DOI 本体，若剥完不存在则不剥。"""
    s = stem(path)
    s = re.sub(r'\s*\(1\)$', '', s)
    s = re.sub(r'main\d*$', 'main', s)
    cand = re.sub(r'\d+$', '', s)
    if cand != s and cand in all_stems():
        return cand
    return s


def norm(t):
    return re.sub(r'\s+', ' ', t or '')


def paper_body(src):
    tp = os.path.join(TXT, stem(src) + '.txt')
    if not os.path.exists(tp):
        return ''
    raw = open(tp, errors='ignore').read()
    m = re.search(r'\nReferences\s*\n', raw)
    return raw[:m.start()] if m else raw


# 人工复核覆盖（逐篇查过原文）：非 Mn d-d 或语义存疑的通道判定。
OVERRIDES = {
    '10.1107@s2056989024006042': ('ligand', '配体与配合物均在 472nm 发蓝光，配体中心 AIE 发光（非 Mn d-d）。'),
    'ph3pomn1': ('mn', 'This emission originates from the tetrahedrally coordinated manganese.'),
    '锰配合物-jacs.5b0829011': ('mn', 'the MnCl3 is responsible for the luminescence；635nm 红光为 Mn 八面体 d-d。'),
    '10.1039@d1ce01534f': ('unresolved', '值上下文为 Ru 亚胺配合物 480–490nm 吸收，非 Mn 发光，值语义待复核。'),
    '10.1039@c9dt03948a': ('unresolved', '570nm 为 MTT 细胞实验读板波长（GI50 测试），属抽取伪影，待复核。'),
    '10.1039@c2dt31173a': ('unresolved', '9s 为磁弛豫时间，非光致发光衰减寿命。'),
    '10.1039@d3dt00701d': ('unresolved', '1018s@37°C 非 Mn d-d 发光衰减（疑似磁弛豫/长余辉），语义待复核。'),
    '10.1021@ja0551685': ('unresolved', 'Mn4 SMM 论文：11s@47K/400s@43K 为磁化弛豫时间，非发光寿命。'),
}


def classify_paper(body):
    """返回 (channel, quote)。"""
    n_st = len(RE_STE.findall(body))
    n_lig = len(RE_LIG.findall(body))
    n_mn = len(RE_MN.findall(body))
    quote = ''
    if n_st and n_st >= n_lig and n_mn < 5:
        m = RE_STE.search(body)
        quote = norm(body[max(0, m.start() - 120):m.start() + 200])[:300]
        return 'ste', quote
    if n_lig and n_lig > n_mn:
        m = RE_LIG.search(body)
        quote = norm(body[max(0, m.start() - 120):m.start() + 200])[:300]
        return 'ligand', quote
    if n_mn:
        m = RE_MN.search(body)
        quote = norm(body[max(0, m.start() - 120):m.start() + 200])[:300]
        return 'mn', quote
    return 'unresolved', ''


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(COL, 'measurements.csv'), newline='')))
    el = [r for r in rows if r.get('sp_target_eligible') == '1']

    groups = defaultdict(list)
    for r in el:
        key = (r['structure_id'], r['property'], r['value_si'], base_stem(r['source_file']),
               tuple(r.get(k, '') for k in COND_KEYS))
        groups[key].append(r)

    bodies = {}
    channels = {}
    for key, members in groups.items():
        src = members[0]['source_file']
        bs = base_stem(src)
        if bs not in bodies:
            bodies[bs] = paper_body(src)
        if bs in OVERRIDES:
            channels[bs] = OVERRIDES[bs]
            continue
        ch, quote = classify_paper(bodies[bs])
        channels[bs] = (ch, quote)

    canonical = []
    for key, members in sorted(groups.items(), key=lambda kv: kv[0]):
        primary = sorted(members, key=lambda r: r['measurement_id'])[0]
        bs = base_stem(primary['source_file'])
        ch, quote = channels[bs]
        row = dict(primary)
        row['emission_channel'] = ch
        row['channel_evidence'] = quote
        row['sp_canonical_observation_id'] = primary['measurement_id']
        row['dedup_role'] = 'primary'
        row['n_repeats'] = str(len(members))
        row['source_measurement_ids_json'] = json.dumps(sorted(m['measurement_id'] for m in members))
        canonical.append(row)

    fields = list(canonical[0])
    with open(TARGET, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(canonical)

    decisions = {'version': 'expanded_v1', 'policy': 'per-paper body-text channel markers; never wavelength thresholds',
                 'papers': {bs: {'emission_channel': ch, 'evidence_quote': q}
                            for bs, (ch, q) in channels.items()}}
    json.dump(decisions, open(os.path.join(OUT_DIR, 'decisions_expanded.json'), 'w'),
              ensure_ascii=False, indent=2)

    summary = {
        'eligible_rows': len(el),
        'canonical_observations': len(canonical),
        'structures': len({r['structure_id'] for r in canonical}),
        'papers': len({base_stem(r['source_file']) for r in canonical}),
        'property_counts': dict(Counter(r['property'] for r in canonical)),
        'channel_counts': dict(Counter(r['emission_channel'] for r in canonical)),
        'unresolved_papers': sorted(bs for bs, (ch, _) in channels.items() if ch == 'unresolved'),
        'non_mn_papers': {bs: ch for bs, (ch, _) in channels.items() if ch != 'mn'},
    }
    json.dump(summary, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
