#!/usr/bin/env python3
"""Mn(II) d5 ligand-field model (AOM + exact 24x24 particle-hole Racah CI + analytic Jacobian)."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_k, '1')
import argparse, csv, io, itertools, json, math, multiprocessing as mp, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import gemmi, numpy as np
from scipy.optimize import least_squares
from sklearn.model_selection import LeaveOneGroupOut
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_canonical_baseline as B
from cif_sites import ELEMENTS, element_of_label
from idem import atomic_write_text
from screen_cif_library import COVALENT_FACTOR, neighbor_environment

ROOT, OUT, SEED = B.ROOT, B.ROOT / '04_models/ligand_field_d5', B.SEED
LF_TABLE, CIF_DIR, BAND_EVIDENCE = ROOT / '03_features/ligand_field_params.csv', ROOT / '01_structures/cifs', OUT / 'band_evidence.json'
EPI_RATIO, MIN_ELEMENT_STRUCTURES, MAX_NEIGHBOR_RADIUS, GAMMA_MAX = 0.25, 3, 3.6, 1.3
DISTANCE_TOLERANCE_A, MIN_MN_MN_A, B0, C0 = 0.05, 6.0, 960.0, 3325.0
JORGENSEN_F, O_PRIOR_SIGMA, O_PRIOR_NM = {'O': 1.00, 'Br': 0.72}, 0.25, 10.0
BAND_ROOTS = {'4T1_G': slice(0, 3), '4T2_G': slice(3, 6), '4A1_4E_G': slice(6, 9)}
TASKS, STRICT = {'emission_nm': None, 'emission_mn_candidate_sensitivity': 'exclude'}, 'lf_d5_bands_cn_oprior_strict'
VARIANTS = {'lf_d5': {}, 'lf_d5_bands': {}, 'lf_d5_bands_cn': dict(cn_stokes=True),
            'lf_d5_bands_cn_oprior': dict(cn_stokes=True, o_prior=True),
            'lf_d5_bands_cn_strict': dict(cn_stokes=True, strict=True), STRICT: dict(cn_stokes=True, o_prior=True, strict=True)}
MODELS, _s = ['training_mean', 'ridge', *VARIANTS, 'ridge_lf'], math.sqrt(3) / 2
Q = np.array([[[0,_s,0],[_s,0,0],[0,0,0]], [[0,0,0],[0,0,_s],[0,_s,0]], [[-.5,0,0],[0,-.5,0],[0,0,1.]], [[0,0,_s],[0,0,0],[_s,0,0]], [[_s,0,0],[0,-_s,0],[0,0,0]]], float)
_Q24, _R0, _CTX = None, {}, {}
_rows = [l for l in LF_TABLE.open(encoding='utf-8-sig') if l.strip() and not l.startswith('#')]
BETA = {r['ligand']: float(r['beta']) for r in csv.DictReader(_rows[:next(i for i, x in enumerate(_rows) if x.startswith(('Mn2+_free', 'compound')))]) if r.get('beta')}
if 'CN' in BETA: BETA.setdefault('C', BETA['CN'])

def _w3j(j1, j2, j3, m1, m2, m3):
    if m1+m2+m3 or abs(m1)>j1 or abs(m2)>j2 or abs(m3)>j3 or not abs(j1-j2)<=j3<=j1+j2: return 0.0
    F = math.factorial
    pre = math.sqrt(F(j1+j2-j3)*F(j1-j2+j3)*F(-j1+j2+j3)/F(j1+j2+j3+1)*F(j1+m1)*F(j1-m1)*F(j2+m2)*F(j2-m2)*F(j3+m3)*F(j3-m3))
    return (-1)**(j1-j2-m3)*pre*sum((-1)**t/(F(t)*F(j3-j2+t+m1)*F(j3-j1+t-m2)*F(j1+j2-j3-t)*F(j1-t-m1)*F(j2-t+m2))
                                    for t in range(max(0, j2-j3-m1, j1-j3+m2), min(j1+j2-j3, j1-m1, j2+m2)+1))

def q24_ops():
    global _Q24
    if _Q24 is not None: return _Q24
    r2, I5 = 1 / math.sqrt(2), np.eye(5)
    u = np.array([[1j*r2,0,0,0,-1j*r2],[0,1j*r2,0,1j*r2,0],[0,0,1,0,0],[0,r2,0,-r2,0],[r2,0,0,0,r2]], complex)
    g2, g4 = (np.array([[(-1)**a*5*_w3j(2,k,2,0,0,0)*_w3j(2,k,2,-a,a-b,b) for b in range(-2,3)] for a in range(-2,3)]) for k in (2, 4))
    def eri(f2, f4):
        g = np.zeros((5,5,5,5), complex)
        for a, b, c in itertools.product(range(5), repeat=3):
            if 0 <= (d := a+b-c) < 5: g[a,b,c,d] = f2*g2[a,c]*g2[d,b] + f4*g4[a,c]*g4[d,b]
        return np.einsum('ia,jb,abcd,kc,ld->ijkl', u.conj(), u.conj(), g, u, u).real
    def h2_ph(e): return (np.einsum('ac,bd->abcd', np.einsum('kijk->ji', e) - np.einsum('kikj->ji', e), I5) + np.einsum('ac,bd->abcd', I5, np.einsum('kikj->ij', e)) - e.transpose(2,1,0,3)).reshape(25, 25)
    e1 = (np.einsum('ac,ib,jd->ijabcd', I5, I5, I5) - np.einsum('bd,ic,ja->ijabcd', I5, I5, I5)).reshape(5, 5, 25, 25)
    U = np.linalg.qr(np.column_stack([I5.ravel()/math.sqrt(5), np.eye(25)[:, 1:]]))[0][:, 1:]
    HB, HC = U.T @ h2_ph(eri(49.0, 0.0)) @ U, U.T @ h2_ph(eri(7.0, 441.0/35.0)) @ U
    _Q24 = (np.einsum('ai,pqab,bj->pqij', U, e1, U), HB, HC, HB + (C0/B0)*HC); return _Q24

def aom_per_ligand(vectors):
    n = np.asarray(vectors, float); n /= np.linalg.norm(n, axis=1, keepdims=True)
    p1 = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [1.,0.,0.], [0.,1.,0.])); p1 /= np.linalg.norm(p1, axis=1, keepdims=True)
    fs, f1, f2 = (np.einsum('la,iab,lb->li', n, Q, v) for v in (n, p1, np.cross(n, p1)))
    return np.einsum('li,lj->lij', fs, fs) + (4.0/3.0*EPI_RATIO)*(np.einsum('li,lj->lij', f1, f1) + np.einsum('li,lj->lij', f2, f2))

def aom_matrix(vectors, weights): return np.einsum('l,lij->ij', np.asarray(weights, float), aom_per_ligand(vectors))
def d5_levels(v, b, c): E1, HB, HC, _ = q24_ops(); return 0.0, np.linalg.eigvalsh(np.einsum('pq,pqij->ij', v, E1) + b*HB + c*HC)
def r0(el): return _R0.setdefault(el, gemmi.Element('Mn').covalent_r + gemmi.Element(el).covalent_r)
def selfcheck():
    b, c, es = B0, C0, 4000.0; e6, q = d5_levels(np.zeros((5,5)), b, c)
    assert np.allclose(q - e6, sorted([10*b+5*c]*9 + [7*b+7*c]*3 + [17*b+5*c]*5 + [22*b+7*c]*7), atol=1e-6)
    oct_, tet = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], float), np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]], float)/math.sqrt(3)
    orb, orb_t = np.linalg.eigvalsh(aom_matrix(oct_, [es]*6)), np.linalg.eigvalsh(aom_matrix(tet, [es]*4))
    dq, dt = orb[3:].mean() - orb[:3].mean(), orb_t[2:].mean() - orb_t[:2].mean()
    e6o, qo = d5_levels(aom_matrix(oct_, [es]*6), b, c); e6t, qt = d5_levels(aom_matrix(tet, [es*dq/dt]*4), b, c)
    assert np.allclose(dq, 3*es - 4*EPI_RATIO*es) and np.isclose(dt, 4/9*dq) and np.isclose(qo[0]-e6o, qt[0]-e6t, atol=1e-6) and qo[0]-e6o < 10*b+5*c
    print(f'selfcheck OK: free-ion terms; Oh 10Dq=3es-4ep; Td=4/9 Oh; d5 Oh/Td equivalence; 4T1 at Dq/B={dq/10/b:.2f}: {qo[0]-e6o:.0f} cm-1')
def prep_site(site):
    E1, _, _, HR = q24_ops(); by_el = {}
    for e, d, m in zip(site['elements'], site['distances'], aom_per_ligand(site['vectors'])): by_el[e] = by_el.get(e, 0.0) + (r0(e)/d)**5 * m
    site.update(_m24={e: np.einsum('pq,pqij->ij', v, E1) for e, v in by_el.items()}, _r24=B0*float(np.mean([BETA[e] for e in site['elements']]))*HR, _cn5=len(site['elements']) >= 5)
    return site

def mn_shells(cif_path, block_name=None):
    doc = gemmi.cif.read(str(ROOT / cif_path))
    st = gemmi.make_small_structure_from_block((doc.find_block(block_name) if block_name else None) or doc.sole_block())
    for s in st.sites:
        if s.element.name == 'X' and (inf := element_of_label(s.label)) in ELEMENTS: s.element = gemmi.Element(inf)
    if not st.cell.is_crystal() or st.spacegroup is None: return [dict(site=None, covered=False, reason='invalid_cell_or_spacegroup')]
    ns, out = gemmi.NeighborSearch(st, 7.0).populate(include_h=False), []
    for c in st.sites:
        if c.element.name != 'Mn' or c.occ <= 0: continue
        near7 = neighbor_environment(st, ns, c, 7.0)
        bonded = [(s, d, v) for s, d, v in near7 if d <= MAX_NEIGHBOR_RADIUS and d <= COVALENT_FACTOR*(c.element.covalent_r+s.element.covalent_r)]
        els = [s.element.name for s, _, _ in bonded]
        reason = 'coordination_outside_3_8' if not 3 <= len(bonded) <= 8 else 'partial_or_disordered_neighbor' if any(s.occ < .99 for s, _, _ in bonded) else 'metal_or_unknown_donor' if any(e not in BETA for e in els) else ''
        mn_d = [d for s, d, _ in near7 if s.element.name == 'Mn']
        e = dict(site=c.label, occupancy=c.occ, elements=els, distances=[d for _, d, _ in bonded], vectors=[list(v) for _, _, v in bonded], covered=not reason, reason=reason, mn_mn_min=float(min(mn_d)) if mn_d else None)
        out.append(prep_site(e) if e['covered'] else e)
    return out or [dict(site=None, covered=False, reason='no_mn_site')]

def load_bands():
    norm, out = (lambda t: re.sub(r'\s+', ' ', t)), {}
    for b in json.loads(BAND_EVIDENCE.read_text())['accepted']:
        txt = next(p for p in (ROOT/'02_extracted/pdf_text'/(os.path.basename(b['source_file'])[:-4]+s) for s in ('1.txt', '.txt')) if p.exists())
        if norm(b['quote']) not in norm(txt.read_text(errors='ignore')): raise ValueError(f"quote not found in {txt.name}")
        out[b['structure_id']] = {k: float(v) for k, v in b['bands_nm'].items()}
    return out

class LigandFieldModel:
    def __init__(self, elements, cn_stokes=False, o_prior=False, strict=False):
        self.elements, self.el_idx, self.cn_stokes, self.o_prior, self.strict, self.n_stokes = list(elements), {e: i for i, e in enumerate(elements)}, cn_stokes, o_prior, strict, 2 if cn_stokes else 1
    def unpack(self, th): n = len(self.elements); return dict(zip(self.elements, th[:n])), th[n], th[n+1:]
    def supports(self, sh): return (not self.strict) or all(e in self.el_idx and (s.get('mn_mn_min') is None or s['mn_mn_min'] >= MIN_MN_MN_A) for s in sh if s['covered'] for e in s['elements'])
    def site_quartets(self, site, th):
        if '_m24' not in site: prep_site(site)
        es, gamma, _ = self.unpack(th); return np.linalg.eigvalsh(gamma*site['_r24'] + sum(es.get(e, es.get('_pooled', 0.0))*m for e, m in site['_m24'].items()))
    def site_energy(self, site, th):
        st = th[len(self.elements)+1:]; return float(self.site_quartets(site, th)[0] - (st[1] if self.cn_stokes and site['_cn5'] else st[0]))
    def predict_bands_nm(self, sh, th):
        q = self.site_quartets(min((s for s in sh if s['covered']), key=lambda s: self.site_energy(s, th)), th); return {k: float(1e7 / q[sl].mean()) for k, sl in BAND_ROOTS.items()}
    def predict_nm(self, sh, th):
        if not self.supports(sh): return np.nan
        e = min(self.site_energy(s, th) for s in sh if s['covered']); return 1e7/e if e > 0 else np.inf
    @classmethod
    def fit(cls, shells_list, targets, weights, bands=(), cn_stokes=False, o_prior=False, strict=False):
        counts = Counter(e for sh in shells_list for e in {x for s in sh if s['covered'] for x in s['elements']})
        own = {e for e, n in counts.items() if n >= MIN_ELEMENT_STRUCTURES} | (set(JORGENSEN_F) if o_prior else set())
        m = cls(sorted(own) + ([] if strict else ['_pooled']), cn_stokes, o_prior, strict)
        keep = np.array([m.supports(x) for x in shells_list])
        sh_k, tgt, sw, b_k = [x for x, k in zip(shells_list, keep) if k], np.asarray(targets)[keep], np.sqrt(np.asarray(weights)[keep]), [(x, o) for x, o in bands if m.supports(x)]
        uniq, uid = [], {}
        for x in sh_k + [b[0] for b in b_k]:
            if id(x) not in uid: uid[id(x)] = len(uniq); uniq.append(x)
        S_M, S_R, S_cn5, slices, n_el = [], [], [], [], len(m.elements)
        for sh in uniq:
            a = len(S_M)
            for s in sh:
                if not s['covered']: continue
                if '_m24' not in s: prep_site(s)
                ma = np.zeros((n_el, 24, 24))
                for e, mat in s['_m24'].items(): ma[m.el_idx[e] if e in m.el_idx else m.el_idx['_pooled']] += mat
                S_M.append(ma); S_R.append(s['_r24']); S_cn5.append(s['_cn5'])
            slices.append((a, len(S_M)))
        S_M, S_R, S_cn5 = np.asarray(S_M), np.asarray(S_R), np.asarray(S_cn5)
        S_M_f, S_M_s, S_R_s = np.ascontiguousarray(S_M.transpose(1,0,2,3).reshape(n_el, -1)), S_M.reshape(len(S_M), n_el, 576), S_R.reshape(len(S_M), 576)
        obs_u, multi, b_info = np.array([uid[id(x)] for x in sh_k]), any(b - a > 1 for a, b in slices), [(uid[id(x)], [(BAND_ROOTS[k], v, 1.0/math.sqrt(len(o))) for k, v in o.items()]) for x, o in b_k]
        n_obs, n_res = len(sh_k), len(sh_k) + sum(len(o) for _, o in b_k) + int(o_prior)
        x0, lo, hi = np.array([3000.]*n_el + [min(1., .9*GAMMA_MAX)] + [1500.]*m.n_stokes), np.array([0.]*n_el + [.5] + [0.]*m.n_stokes), np.array([15000.]*n_el + [GAMMA_MAX] + [6000.]*m.n_stokes)
        iO, iBr = (m.el_idx['O'], m.el_idx['Br']) if o_prior else (0, 0)
        a_idx = np.flatnonzero([np.any(S_M_f[i]) or (o_prior and i in (iO, iBr)) for i in range(n_el)] + [True]*(1+m.n_stokes))
        def _full(xa): th = x0.copy(); th[a_idx] = xa; return th
        def eval_b(th, vec=False):
            H = (th[:n_el] @ S_M_f).reshape(-1, 24, 24) + th[n_el]*S_R
            vals, vecs = np.linalg.eigh(H) if vec else (np.linalg.eigvalsh(H), None)
            st = th[n_el+1:]; e_em = vals[:,0] - (np.where(S_cn5, st[1], st[0]) if cn_stokes else st[0])
            best = np.array([a + int(np.argmin(e_em[a:b])) for a, b in slices]) if multi else np.arange(len(uniq))
            return vals, vecs, best, e_em[best]
        def residual(xa):
            th = _full(xa); vals, _, best, u_e = eval_b(th, False); eo, out = u_e[obs_u], np.empty(n_res)
            out[:n_obs] = sw * np.where(eo > 0, 1e7/np.where(eo > 0, eo, 1.0) - tgt, 1e3); pos = n_obs
            for ui, items in b_info:
                q = vals[best[ui]]
                for sl, v, invs in items: out[pos] = (1e7/q[sl].mean() - v)*invs; pos += 1
            if o_prior: out[pos] = O_PRIOR_NM*(math.log(max(th[iO],1.)/max(th[iBr],1.)) - math.log(JORGENSEN_F['O']/JORGENSEN_F['Br']))/O_PRIOR_SIGMA
            return out
        def jac(xa):
            th = _full(xa); vals, vecs, best, u_e = eval_b(th, True); J = np.zeros((n_res, len(x0)))
            psi0 = vecs[best, :, 0]; P0 = (psi0[:,:,None]*psi0[:,None,:]).reshape(len(best), 576)
            eo = u_e[obs_u]; fac = np.where(eo > 0, -sw*1e7/np.where(eo > 0, eo**2, 1.0), 0.0)
            J[:n_obs, :n_el], J[:n_obs, n_el] = fac[:,None]*np.einsum('uk,uek->ue', P0, S_M_s[best])[obs_u], fac*np.einsum('uk,uk->u', P0, S_R_s[best])[obs_u]
            if cn_stokes: is5 = S_cn5[best[obs_u]]; J[:n_obs, n_el+1], J[:n_obs, n_el+2] = -fac*(~is5), -fac*is5
            else: J[:n_obs, n_el+1] = -fac
            pos = n_obs
            for ui, items in b_info:
                si = best[ui]; q, Vs = vals[si], vecs[si]
                for sl, _, invs in items:
                    P = Vs[:, sl]; rho = (P @ P.T).ravel(); fb = -1e7/(q[sl].mean()**2)*invs/P.shape[1]
                    J[pos, :n_el], J[pos, n_el] = fb*(S_M_s[si] @ rho), fb*float(S_R_s[si] @ rho); pos += 1
            if o_prior: c = O_PRIOR_NM / O_PRIOR_SIGMA; J[pos, iO] = c/th[iO] if th[iO] > 1 else 0; J[pos, iBr] = -c/th[iBr] if th[iBr] > 1 else 0
            return J[:, a_idx]
        m.result = least_squares(residual, x0[a_idx], jac=jac, bounds=(lo[a_idx], hi[a_idx]), x_scale=np.abs(x0[a_idx])+1, max_nfev=400)
        m.theta, m.counts, m.n_band_structures, m.n_fit_rows, m.n_unsupported_rows = _full(m.result.x), dict(counts), len(b_k), int(keep.sum()), int((~keep).sum())
        return m
    def params(self):
        es, gamma, st = self.unpack(self.theta); st_d = dict(stokes_cn4_cm1=float(st[0]), stokes_cn5plus_cm1=float(st[1])) if self.cn_stokes else dict(stokes_cm1=float(st[0]))
        return dict(e_sigma_cm1={k: float(v) for k, v in es.items()}, gamma=float(gamma), **st_d, cn_stokes=self.cn_stokes, o_prior=self.o_prior, strict=self.strict, n_fit_rows=self.n_fit_rows, n_unsupported_rows=self.n_unsupported_rows, e_pi_over_e_sigma=EPI_RATIO, cost=float(self.result.cost), nfev=int(self.result.nfev), success=bool(self.result.success), element_structure_counts=self.counts, n_band_structures=self.n_band_structures)

def _run_fold(job):
    task, protocol, fold, tr, te = job; frame, num, cats, shells, bands = _CTX[task], _CTX['num'], _CTX['cats'], _CTX['shells'], _CTX['bands']
    train, test = frame.iloc[tr].copy(), frame.iloc[te].copy()
    if any(set(train[k]) & set(test[k]) for k in ['paper_doi', 'structure_id', 'structure_key'] + (['family_id'] if protocol == 'family' else [])): raise ValueError('Group leakage')
    f_out = {n: B.fit_predict(n, train, test, num, cats)[1] for n in ('training_mean', 'ridge')}
    tr_sh, tr_y, tr_w = [shells[s] for s in train.structure_id], train.target.to_numpy(), B.structure_weights(train)
    tr_ids = set(train.structure_id); tr_bands = [(shells[s], bands[s]) for s in sorted(bands) if s in tr_ids]
    fitted, f_fits, f_boof = {}, [], []
    for name, opts in VARIANTS.items():
        mdl = fitted[name] = LigandFieldModel.fit(tr_sh, tr_y, tr_w, () if name == 'lf_d5' else tr_bands, **opts)
        f_fits.append(dict(task=task, protocol=protocol, fold=fold, model=name, **mdl.params()))
        f_out[name] = np.array([mdl.predict_nm(shells[s], mdl.theta) for s in test.structure_id])
    train['lf_pred_nm'], test['lf_pred_nm'] = [fitted['lf_d5'].predict_nm(shells[s], fitted['lf_d5'].theta) for s in train.structure_id], f_out['lf_d5']
    f_out['ridge_lf'] = B.fit_predict('ridge', train, test, num + ['lf_pred_nm'], cats)[1]
    for sid in sorted(set(test.structure_id) & set(bands)):
        for name, mdl in fitted.items():
            if mdl.supports(shells[sid]):
                pred = mdl.predict_bands_nm(shells[sid], mdl.theta)
                f_boof.extend(dict(task=task, protocol=protocol, model=name, fold=fold, structure_id=sid, band=k, actual_nm=v, predicted_nm=pred[k], absolute_error_nm=abs(pred[k]-v)) for k, v in bands[sid].items())
    return task, protocol, fold, te, float(train.target.min()), float(train.target.max()), f_out, f_fits, f_boof

def load_frame():
    frame, num, cats = B.prepare(); frame = frame[frame.property == 'emission_nm'].reset_index(drop=True)
    reg = {r['structure_id']: r['cif_path'] for r in csv.DictReader((ROOT/'03_curated/collected/structures.csv').open())}
    blk = {r['structure_key']: r['block'] for r in map(json.loads, (B.SCREEN/'modeling_features.jsonl').open())}
    items = sorted(set(zip(frame.structure_id, frame.structure_key))); q24_ops()
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex: cache = dict(zip((sid for sid, _ in items), ex.map(lambda it: mn_shells(reg[it[0]], blk.get(it[1])), items)))
    frame['lf_covered'] = [any(s['covered'] for s in cache[sid]) for sid in frame.structure_id]; return frame, num, cats, cache

def evaluate_all(covered, num, cats, shells, bands):
    _CTX.clear(); _CTX.update(num=num, cats=cats, shells=shells, bands=bands); jobs, frames = [], {}
    for task, rule in TASKS.items():
        sub = (covered[covered.sensitivity_exclusion == ''] if rule else covered).reset_index(drop=True); _CTX[task] = frames[task] = sub
        for protocol in ('paper', 'family'):
            gcol = 'paper_group' if protocol == 'paper' else 'family_group'
            jobs.extend((task, protocol, fold, tr, te) for fold, (tr, te) in enumerate(LeaveOneGroupOut().split(sub, groups=sub[gcol].to_numpy()), 1))
    ctx = mp.get_context('fork') if 'fork' in mp.get_all_start_methods() else mp.get_context()
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 4, mp_context=ctx) as pool: res = list(pool.map(_run_fold, jobs))
    metrics, predictions, fits, band_oof, by_tp = [], [], [], [], {(t, p): [] for t in TASKS for p in ('paper', 'family')}
    for item in res: by_tp[(item[0], item[1])].append(item)
    def bs(inv, G, w, cnt, den, truth, p, b):
        ae, be = np.abs(p - truth), np.abs(b - truth)
        return dict(mae_ci95=np.quantile((cnt @ np.bincount(inv, weights=w*ae, minlength=G))/den, [.025,.975]).tolist(), improvement_over_mean_ci95=np.quantile((cnt @ np.bincount(inv, weights=w*(be-ae), minlength=G))/den, [.025,.975]).tolist())
    for task, protocol in by_tp:
        sub, gcol = frames[task], ('paper_group' if protocol == 'paper' else 'family_group')
        groups, out = sub[gcol].to_numpy(), {m: np.full(len(sub), np.nan) for m in MODELS}
        for _, _, fold, te, tmin, tmax, f_out, f_fits, f_boof in sorted(by_tp[(task, protocol)], key=lambda x: x[2]):
            for m, v in f_out.items(): out[m][te] = v
            fits.extend(f_fits); band_oof.extend(f_boof)
            for j, r in enumerate(sub.iloc[te].itertuples()):
                predictions.extend(dict(task=task, protocol=protocol, model=n, fold=fold, validation_group=str(groups[te[0]]), measurement_id=r.measurement_id, structure_id=r.structure_id, paper_doi=r.paper_doi, family_id=r.family_id, family_label=r.family_label, actual=float(r.target), predicted=float(p := out[n][te[j]]), absolute_error=float(abs(p-r.target)), unit='nm', unsupported=bool(np.isnan(p)), outside_training_target_range=bool(p < tmin or p > tmax), source_file=r.source_file, pdf_page=r.pdf_page) for n in MODELS)
        supported = np.isfinite(out[STRICT])
        for scope, rows in [('covered', np.ones(len(sub), bool)), ('strict_supported', supported)]:
            ss = sub[rows].reset_index(drop=True); truth, scored = ss.target.to_numpy(), []
            _, inv = np.unique(ss[gcol].to_numpy(), return_inverse=True); G, rng, w = int(inv.max())+1, np.random.default_rng(SEED), B.structure_weights(ss)
            cnt = np.array([np.bincount(rng.choice(G, G, replace=True), minlength=G) for _ in range(B.N_BOOTSTRAP)], float); den = cnt @ np.bincount(inv, weights=w, minlength=G)
            for name, p in out.items():
                p = p[rows]
                if not np.isfinite(p).all():
                    if scope == 'covered' and 'strict' in name: continue
                    raise ValueError(f'{name}: nonfinite OOF prediction')
                scored.append(dict(task=task, protocol=protocol, scope=scope, model=name, n_observations=len(ss), n_structures=ss.structure_key.nunique(), n_papers=ss.paper_doi.nunique(), n_families=ss.family_id.nunique(), n_validation_groups=ss[gcol].nunique(), unit='nm', n_unsupported_observations=int((~supported).sum()) if name == STRICT else 0, **B.score(ss, truth, p), **bs(inv, G, w, cnt, den, truth, p, out['training_mean'][rows]), improvement_over_ridge_ci95=bs(inv, G, w, cnt, den, truth, p, out['ridge'][rows])['improvement_over_mean_ci95']))
            print(task, protocol, scope, len(ss), 'obs', [(m['model'], round(m['mae'], 2)) for m in scored], flush=True); metrics.extend(scored)
    return metrics, predictions, fits, band_oof

def _library_one(args):
    path, theta, elements, opts, ranges = args
    try:
        shells = mn_shells(path)
        if not any(s['covered'] for s in shells): return dict(cif=path, covered=False, reason=';'.join(sorted({s['reason'] for s in shells})))
        model = LigandFieldModel(elements, **opts); model.theta = np.asarray(theta)
        if not model.supports(shells):
            r = 'mn_mn_coupling' if not all(s.get('mn_mn_min') is None or s['mn_mn_min'] >= MIN_MN_MN_A for s in shells if s['covered']) else 'unsupported_donor:' + ''.join(sorted({e for s in shells if s['covered'] for e in s['elements']} - set(elements)))
            return dict(cif=path, covered=False, reason=r)
        if outside := sorted({e for s in shells if s['covered'] for e, d in zip(s['elements'], s['distances']) if not ranges[e][0]-DISTANCE_TOLERANCE_A <= d <= ranges[e][1]+DISTANCE_TOLERANCE_A}):
            return dict(cif=path, covered=False, reason='outside_training_geometry:' + ''.join(outside))
        site_e = [(s['site'], model.site_energy(s, model.theta)) for s in shells if s['covered']]; label, e = min(site_e, key=lambda x: x[1])
        return dict(cif=path, covered=True, reason='', emitting_site=label, n_mn_sites=len(shells), n_covered_sites=len(site_e), predicted_emission_cm1=round(e, 1), predicted_emission_nm=round(1e7/e, 2) if e > 0 else None)
    except Exception as exc: return dict(cif=path, covered=False, reason='parse_error:' + type(exc).__name__)

def write_csv(path, rows):
    buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n'); w.writeheader(); w.writerows(rows); atomic_write_text(str(path), buf.getvalue())

def main():
    global OUT, GAMMA_MAX
    ap = argparse.ArgumentParser(); ap.add_argument('--selfcheck', action='store_true'); ap.add_argument('--library', action='store_true'); ap.add_argument('--gamma-max', type=float, default=GAMMA_MAX); args = ap.parse_args()
    if args.gamma_max != GAMMA_MAX: GAMMA_MAX = args.gamma_max; OUT = OUT.with_name(OUT.name + f'_posthoc_gamma_max_{GAMMA_MAX:g}')
    selfcheck()
    if args.selfcheck: return
    OUT.mkdir(parents=True, exist_ok=True); frame, num, cats, shells = load_frame(); bands = load_bands()
    if missing := sorted(set(bands) - {s for s in shells if any(x['covered'] for x in shells[s])}): raise ValueError(f'band structures outside covered set: {missing}')
    coverage = dict(observations=len(frame), structures=frame.structure_id.nunique(), covered_observations=int(frame.lf_covered.sum()), covered_structures=int(frame[frame.lf_covered].structure_id.nunique()),
                    uncovered=sorted({(sid, ';'.join(sorted({s['reason'] for s in shells[sid]}))) for sid in frame[~frame.lf_covered].structure_id}))
    print('coverage', {k: v for k, v in coverage.items() if k != 'uncovered'}, flush=True); covered = frame[frame.lf_covered].reset_index(drop=True)
    metrics, predictions, fits, band_oof = evaluate_all(covered, num, cats, shells, bands)
    cov_sh, cov_y, cov_w, all_bands = [shells[s] for s in covered.structure_id], covered.target.to_numpy(), B.structure_weights(covered), [(shells[s], bands[s]) for s in sorted(bands)]
    full, full_fits = LigandFieldModel.fit(cov_sh, cov_y, cov_w), {k: LigandFieldModel.fit(cov_sh, cov_y, cov_w, all_bands, **o) for k, o in VARIANTS.items() if k != 'lf_d5'}
    site_rows = [dict(structure_id=sid, site=s['site'], covered=s['covered'], reason=s['reason'], occupancy=s.get('occupancy'), donors=''.join(sorted(s.get('elements', []))), cn=len(s.get('elements', [])), mean_distance_A=float(np.mean(s['distances'])) if s.get('distances') else None, mn_mn_min_A=s.get('mn_mn_min')) for sid in sorted(shells) for s in shells[sid]]
    write_csv(OUT/'metrics.csv', [{k: json.dumps(v) if isinstance(v, list) else v for k, v in m.items()} for m in metrics]); write_csv(OUT/'oof_predictions.csv', predictions); write_csv(OUT/'mn_sites.csv', site_rows); write_csv(OUT/'band_oof.csv', band_oof); B.dump(OUT/'fold_fits.json', fits)
    ranges = {}
    for sid in set(covered.structure_id):
        for s in shells[sid]:
            for e, d in (zip(s['elements'], s['distances']) if s['covered'] else ()): lo, hi = ranges.get(e, (d, d)); ranges[e] = (min(lo, d), max(hi, d))
    library = None
    if args.library:
        paths = sorted(str(p.relative_to(ROOT)) for p in CIF_DIR.glob('*.cif'))
        with ProcessPoolExecutor() as pool: library = list(pool.map(_library_one, [(p, full_fits[STRICT].theta.tolist(), full_fits[STRICT].elements, VARIANTS[STRICT], ranges) for p in paths], chunksize=16))
        write_csv(OUT/'library_predictions.csv', library)
    inputs = [B.TARGETS, B.FAMILIES, B.SCREEN/'modeling_features.jsonl', LF_TABLE, BAND_EVIDENCE, ROOT/'03_curated/collected/structures.csv', Path(__file__), Path(B.__file__)]
    B.dump(OUT/'results.json', dict(coverage=coverage, metrics=metrics, all_data_fit=full.params(), all_data_fit_bands={k: m.params() for k, m in full_fits.items()}, band_structures=sorted(bands), training_distance_ranges_A=ranges, distance_tolerance_A=DISTANCE_TOLERANCE_A,
           library=None if library is None else dict(model=STRICT, cifs=len(library), covered=sum(r['covered'] for r in library), reasons=dict(Counter(r['reason'] for r in library if not r['covered']))),
           physics=dict(model='AOM (e_pi/e_sigma fixed) + Racah B,C exact d5 CI in M_S=3/2 sector; r^-5 distance scaling; B from nephelauxetic beta table x fitted gamma; C/B = C0/B0; constant Stokes shift; lowest-energy covered Mn site emits', not_modelled=['spin-orbit coupling', 'vibronic band shape', 'Mn-Mn exchange / concentration', 'temperature', 'second-sphere / lattice polarisation']),
           gamma_max=GAMMA_MAX, posthoc_sensitivity=OUT.name != 'ligand_field_d5', model_selection='lf_d5 / lf_d5_bands fixed before evaluation; cn/oprior/strict are post-hoc variants. All models reported.',
           validation_scope='Internal grouped CV on LF-covered subset; no independent external dataset. Predictions are model outputs, not measurements.', experimental_values_unchanged=True))
    artifacts = ['results.json', 'metrics.csv', 'oof_predictions.csv', 'mn_sites.csv', 'fold_fits.json', 'band_oof.csv'] + (['library_predictions.csv'] if library else [])
    B.dump(OUT/'manifest.json', dict(input_sha256={str(p.relative_to(ROOT)): B.sha(p) for p in inputs}, seed=SEED, output_sha256={a: B.sha(OUT/a) for a in artifacts}))
    print('Saved', OUT, flush=True)

if __name__ == '__main__': main()
