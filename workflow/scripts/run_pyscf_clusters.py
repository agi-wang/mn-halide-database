#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_pyscf_clusters.py — 在 9950X3D 服务器上运行配位簇的开源 DFT 高通量计算

方法与物理量定义：
1. UKS 开壳层 DFT，泛函 B3LYP-D3(BJ)，基组 def2-SVP (平衡精度与多核高通量吞吐)；
2. Mn(II) d5 高自旋开壳层 (2S=5, mult=6)；
3. 提取特征物理量：
   - 10Dq 代用量：Mn 局域 3d 轨道（已占据 alpha 3d 流形）在 KS 轨道能量上的展宽/跨度 (cm^-1)；
   - 共价度 (nephelauxetic proxy)：5 - Mn 3d Mulliken/Löwdin 电子布居；
   - KS HOMO-LUMO 间隙 (eV)；
   - 自旋污染度 <S^2>。
"""
import os, sys, glob, re, json, time, argparse, csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from pyscf import gto, dft, scf, lib

HARTREE_TO_CM = 219474.6313702
HARTREE_TO_EV = 27.211386245988

FIELDNAMES = ["cluster", "n_atoms", "charge", "mult", "scf_ok",
              "energy_hartree", "dq10_cm", "mn_3d_pop", "covalency",
              "homo_lumo_gap_ev", "s_squared", "elapsed_sec", "note"]

def run_cluster(xyz_path, n_threads=8, basis='def2-svp'):
    lib.num_threads(n_threads)
    lines = open(xyz_path).read().splitlines()
    nat = int(lines[0])
    comment = lines[1]
    name = os.path.basename(xyz_path).replace('.xyz', '')
    
    m_chg = re.search(r"charge (-?\d+)", comment)
    m_mult = re.search(r"mult (\d+)", comment)
    chg = int(m_chg.group(1)) if m_chg else 0
    mult_comment = int(m_mult.group(1)) if m_mult else 6
    
    atoms = []
    for ln in lines[2:2 + nat]:
        parts = ln.split()
        if len(parts) >= 4:
            atoms.append((parts[0], (float(parts[1]), float(parts[2]), float(parts[3]))))
    
    # 自旋按电子数奇偶定（与 gen_orca_inputs 的 spin_for 一致）：奇数电子 →
    # Mn(II) d5 高自旋 spin=5；偶数电子的脏切簇 → spin=4。注释里的 mult 不可信。
    _Z = {"H":1,"He":2,"Li":3,"Be":4,"B":5,"C":6,"N":7,"O":8,"F":9,"Ne":10,
          "Na":11,"Mg":12,"Al":13,"Si":14,"P":15,"S":16,"Cl":17,"Ar":18,
          "K":19,"Ca":20,"Sc":21,"Ti":22,"V":23,"Cr":24,"Mn":25,"Fe":26,
          "Co":27,"Ni":28,"Cu":29,"Zn":30,"Ga":31,"Ge":32,"As":33,"Se":34,
          "Br":35,"Kr":36,"Rb":37,"Sr":38,"Y":39,"Zr":40,"Nb":41,"Mo":42,
          "Tc":43,"Ru":44,"Rh":45,"Pd":46,"Ag":47,"Cd":48,"In":49,"Sn":50,
          "Sb":51,"Te":52,"I":53,"Xe":54}
    nelec = sum(_Z.get(a[0], 0) for a in atoms) - chg
    spin = 5 if nelec % 2 == 1 else 4
    mult = spin + 1
    spin_note = '' if mult == mult_comment else f'spin-parity({mult_comment}->{mult})'
            
    # 构建分子
    mol = gto.Mole()
    mol.atom = atoms
    mol.charge = chg
    mol.spin = spin
    mol.basis = basis
    mol.max_memory = 4000
    mol.verbose = 0
    mol.build()
    
    # UKS B3LYP（收敛策略沿用 dft_10dq.py 已验证写法：minao 初猜 + 阻尼 + newton 回退）
    mf = dft.UKS(mol)
    mf.xc = 'b3lyp'
    mf.conv_tol = 1e-6
    mf.max_cycle = 200
    mf.damp = 0.5
    mf.init_guess = 'minao'

    t0 = time.time()
    try:
        energy = mf.kernel()
    except Exception:
        pass
    if not getattr(mf, 'converged', False):
        try:
            mf2 = dft.UKS(mol)
            mf2.xc = 'b3lyp'
            mf2.conv_tol = 1e-6
            mf2.max_cycle = 200
            mf2.init_guess = 'minao'
            mf2 = mf2.newton()
            mf2.kernel()
            if getattr(mf2, 'converged', False):
                mf = mf2
        except Exception:
            pass
    elapsed = time.time() - t0
    scf_ok = getattr(mf, 'converged', False)
    energy = getattr(mf, 'e_tot', None)

    # Mn 3d AO 索引（pyscf 标签 "0 Mn 3dxy"；def2-SVP 在 Mn 上另带 4d 极化壳层，
    # 必须严格限定 3d 壳）—— 与 dft_10dq.py 相同定义
    ao_labels = mol.ao_labels()
    d_idx = [i for i, lb in enumerate(ao_labels)
             if len(lb.split()) >= 3 and lb.split()[1] == 'Mn'
             and lb.split()[2].startswith('3d')]

    # --- Mulliken 布居（alpha+beta 合计密度）-> 共价度 ---
    dm = mf.make_rdm1()
    dm = dm[0] + dm[1] if getattr(dm, 'ndim', 2) == 3 else dm
    s = mf.get_ovlp()
    pop = np.einsum('ij,ji->i', dm, s)
    mn_3d_pop = float(np.sum(pop[d_idx])) if len(d_idx) >= 5 else float('nan')
    covalency = 5.0 - mn_3d_pop

    # --- 10Dq：占据 alpha MO 中 3d 权重最大的 5 个轨道的 KS 能量宽度 ---
    mo_e = np.asarray(mf.mo_energy, dtype=float)
    mo_c = np.asarray(mf.mo_coeff, dtype=float)
    mo_occ = np.asarray(mf.mo_occ, dtype=float)
    if mo_e.ndim == 2:
        mo_e = mo_e[0]; mo_c = mo_c[0]; mo_occ = mo_occ[0]
    dq10_cm = None
    if len(d_idx) >= 5:
        dmask = np.zeros(mo_c.shape[0], bool); dmask[d_idx] = True
        w = np.sum(mo_c[dmask] ** 2, axis=0)
        wocc = w * (mo_occ > 0)
        top = np.argsort(wocc)[::-1][:5]
        if wocc[top[0]] >= 0.10:
            dq10_cm = float((mo_e[top].max() - mo_e[top].min()) * HARTREE_TO_CM)

    # HOMO-LUMO（alpha 通道）
    homo = max(mo_e[mo_occ > 0.5])
    lumo = min(mo_e[mo_occ < 0.5])
    gap_ev = float((lumo - homo) * HARTREE_TO_EV)

    # Spin contamination
    ss, _mult_out = mf.spin_square()

    return {
        'cluster': name,
        'n_atoms': nat,
        'charge': chg,
        'mult': mult,
        'scf_ok': bool(scf_ok),
        'energy_hartree': float(energy) if energy is not None else None,
        'dq10_cm': round(dq10_cm, 1) if dq10_cm is not None else None,
        'mn_3d_pop': round(mn_3d_pop, 3),
        'covalency': round(covalency, 3),
        'homo_lumo_gap_ev': round(gap_ev, 3),
        's_squared': round(float(ss), 3),
        'elapsed_sec': round(elapsed, 2),
        'note': spin_note if scf_ok else 'not-converged'
    }

def _task(xyz_path, n_threads, basis):
    try:
        return run_cluster(xyz_path, n_threads=n_threads, basis=basis)
    except Exception as e:
        return {
            'cluster': os.path.basename(xyz_path).replace('.xyz', ''),
            'scf_ok': False,
            'note': str(e)[:300]
        }

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('xyz_dir', nargs='?', default='dft_clusters')
    ap.add_argument('out_csv', nargs='?', default='pyscf_clusters_results.csv')
    ap.add_argument('--jobs', type=int, default=4,
                    help='parallel worker processes (default 4)')
    ap.add_argument('--threads', type=int, default=8,
                    help='BLAS threads per worker (default 8)')
    ap.add_argument('--basis', default='def2-svp')
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.xyz_dir, '*.xyz')))
    done = set()
    if os.path.exists(args.out_csv):
        with open(args.out_csv) as pf:
            done = {r['cluster'] for r in csv.DictReader(pf)
                    if r.get('scf_ok') == 'True'}
        files = [f for f in files
                 if os.path.basename(f).replace('.xyz', '') not in done]
    print(f'total={len(done) + len(files)} done={len(done)} todo={len(files)} '
          f'jobs={args.jobs} threads={args.threads} basis={args.basis}', flush=True)

    n_todo = len(files)
    finished = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex, \
            open(args.out_csv, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDNAMES, extrasaction='ignore')
        if os.path.getsize(args.out_csv) == 0:
            w.writeheader()
        futs = {ex.submit(_task, f, args.threads, args.basis): f for f in files}
        for fut in as_completed(futs):
            res = fut.result()
            w.writerow(res)
            fh.flush()
            finished += 1
            if res.get('scf_ok'):
                print(f'[{finished}/{n_todo}] {res["cluster"]:20s} SCF=OK '
                      f'10Dq={res["dq10_cm"]} cm^-1 Cov={res["covalency"]:.3f} '
                      f'time={res["elapsed_sec"]}s', flush=True)
            else:
                print(f'[{finished}/{n_todo}] {res["cluster"]:20s} '
                      f'FAILED: {res.get("note", "scf_not_converged")}', flush=True)
    print(f'DONE. Results appended to {args.out_csv}')
