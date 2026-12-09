#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_fragments_smiles.py — CIF → 有机碎片 SMILES（阳离子+配体）。

思路：gemmi 全展开（含 H），共价半径连通分量。
  - 含 Mn 的分量：拆出与 Mn 成键的有机原子团 → 配体（发光分子本体的
    一部分，保留进特征）
  - 不含 Mn 的有机分量 → 抗衡阳离子 / 溶剂
  - 单原子分量（游离卤素、金属离子）→ 丢弃
每个有机分量导出 XYZ → rdDetermineBonds 推连通与键级 → RDKit mol →
canonical SMILES；同一 SMILES 去重。结构级输出为拼接的
'ligand_smiles'/'counterion_smiles' + 全部碎片的 union Morgan FP。

输出：03_features/fragment_smiles.csv（pilot 先跑 canonical 结构）
用法：python3 scripts/extract_fragments_smiles.py [--all|--canon]
"""
import os, sys, csv, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import time
import multiprocessing as mp
import multiprocessing.connection as mp_conn
from multiprocessing import cpu_count
import numpy as np
import gemmi
from scipy.spatial import cKDTree
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds
from rdkit.Chem import AllChem, DataStructs

RDLogger.DisableLog("rdApp.*")  # 禁 valence 刷屏

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIF_DIR = os.path.join(WS, "01_structures/cifs")
CANON = os.path.join(WS, "03_curated/collected/reviewed_structure_properties_expanded.csv")
OUT = os.path.join(WS, "03_features/fragment_smiles.csv")

COV = {"H":0.32,"B":0.85,"C":0.76,"N":0.71,"O":0.66,"F":0.64,"P":1.11,"S":1.02,
       "Cl":0.99,"Br":1.14,"I":1.33,"Si":1.16,"Se":1.16}
COVM = dict(COV); COVM["Mn"] = 1.39
BOND_TOL = 1.25
ORGANIC = {"C","N","O","P","S","B","H","Si","Se"}


def unit_cell_atoms(st):
    """晶胞内全部原子（gemmi 已做对称展开与特殊位置去重）；无序只保留
    PART 0 与 ±1，并剔除 0.7 Å 内重叠位点（保留占有率高者）。"""
    sites = sorted(st.get_all_unit_cell_sites(), key=lambda x: -x.occ)
    els, fr = [], []
    for x in sites:
        if abs(x.disorder_group) > 1:
            continue
        f = np.array([x.fract.x, x.fract.y, x.fract.z]) % 1.0
        els.append(x.element.name); fr.append(f)
    if not fr:
        return [], np.zeros((0, 3)), np.eye(3)
    M = np.array(st.cell.orth.mat.tolist())
    cart = np.array(fr) @ M.T
    keep = []
    if len(cart):
        tree = cKDTree(_images(cart, M)[0])
        n = len(cart); drop = set()
        for i in range(n):
            if i in drop:
                continue
            keep.append(i)
            for j in tree.query_ball_point(cart[i], 0.7):
                if j % n != i:
                    drop.add(j % n)
    return [els[i] for i in keep], cart[keep], M


def _images(cart, M):
    shifts = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    vec = shifts @ M.T
    return (cart[None, :, :] + vec[:, None, :]).reshape(-1, 3), vec


def components(els, cart, M):
    """周期 KD-tree 成键 + BFS 展开：每个分子完整、坐标连续。
    返回 [(symbols, xyz, touches_mn)]"""
    n = len(els)
    if n == 0:
        return []
    sup, vec = _images(cart, M)
    tree = cKDTree(sup)
    rmax = 2 * max(COVM.values()) * BOND_TOL
    adj = [[] for _ in range(n)]
    mn_touch = set()
    for i in range(n):
        for jj in tree.query_ball_point(cart[i], rmax):
            j, s = jj % n, jj // n
            d = np.linalg.norm(sup[jj] - cart[i])
            if d < 0.05:
                continue
            ei, ej = els[i], els[j]
            if d > (COVM.get(ei, 1.0) + COVM.get(ej, 1.0)) * BOND_TOL:
                continue
            if ei == "Mn" or ej == "Mn":
                if ei != "Mn":
                    mn_touch.add(i)
                continue
            adj[i].append((j, vec[s]))
    seen, comps = set(), []
    for s0 in range(n):
        if s0 in seen or els[s0] == "Mn" or not adj[s0]:
            continue
        pos = {s0: cart[s0]}; stack = [s0]; seen.add(s0)
        while stack:
            u = stack.pop()
            for v, sh in adj[u]:
                if v not in seen:
                    seen.add(v)
                    pos[v] = pos[u] + (cart[v] + sh - cart[u])
                    stack.append(v)
        idx = list(pos)
        comps.append(([els[i] for i in idx], np.array([pos[i] for i in idx]),
                      bool(set(idx) & mn_touch)))
    return comps


def frag_smiles(syms, xyzs, touch):
    """XYZ→mol。仅对含 H 且 ≤80 原子的完整碎片推键级（缺 H 会让键级
    组合搜索爆炸），按常见电荷依次尝试；否则回退单键骨架。"""
    n = len(syms)
    lines = [f"{e:>2} {x:12.6f} {y:12.6f} {z:12.6f}" for e, (x, y, z) in zip(syms, xyzs)]
    xyz = f"{n}\nfrag\n" + "\n".join(lines) + "\n"
    try:
        m = Chem.MolFromXYZBlock(xyz)
        rdDetermineBonds.DetermineConnectivity(m)
        maxdeg = {"H": 1, "C": 4, "N": 4, "O": 2}
        if any(a.GetDegree() > maxdeg.get(a.GetSymbol(), 6) for a in m.GetAtoms()):
            return "", "disorder_overlap"  # 残余无序/对称重叠，不输出伪结构
        if "H" in syms and n <= 150:
            # xyz2mol 只认 P 的 3/5 价，四配位鏻会被写成 P=C 叶立德；
            # 先按铵（N, X4 → N+）推键级，再换回 P
            p4 = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "P" and a.GetDegree() == 4]
            for i in p4:
                m.GetAtomWithIdx(i).SetAtomicNum(7)
            best = None
            for q in ((0, -1, -2, 1) if touch else (1, 2, 3, 4, 0)):
                try:
                    mq = Chem.Mol(m)
                    rdDetermineBonds.DetermineBondOrders(mq, charge=q)
                except Exception:
                    continue
                k = sum(abs(a.GetFormalCharge()) for a in mq.GetAtoms())
                # 惩罚 P/S=C 叶立德式写法与阳离子上的负电中心（鏻盐应为 P+）
                k += 10 * sum(1 for bd in mq.GetBonds()
                              if bd.GetBondType() == Chem.BondType.DOUBLE
                              and {bd.GetBeginAtom().GetSymbol(), bd.GetEndAtom().GetSymbol()} in ({"P", "C"}, {"S", "C"}))
                if not touch:
                    k += 10 * sum(1 for a in mq.GetAtoms() if a.GetFormalCharge() < 0)
                if best is None or k < best[0]:
                    best = (k, mq)
            for i in p4:
                m.GetAtomWithIdx(i).SetAtomicNum(15)
            if best:
                mb = best[1]
                for i in p4:
                    mb.GetAtomWithIdx(i).SetAtomicNum(15)
                Chem.SanitizeMol(mb)
                return Chem.MolToSmiles(Chem.RemoveHs(mb)), "ok"
        m2 = Chem.RWMol(m)
        for b in m2.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
        m3 = m2.GetMol()
        m3.UpdatePropertyCache(strict=False)
        m3 = Chem.RemoveHs(m3, sanitize=False)
        return Chem.MolToSmiles(m3, isomericSmiles=False), "single_bond"
    except Exception as e:
        return "", f"{type(e).__name__}"


def process_structure(sid):
    cif = os.path.join(CIF_DIR, sid + ".cif")
    if not os.path.exists(cif):
        return {"structure_id": sid, "status": "no_cif"}
    try:
        st = gemmi.read_small_structure(cif)
    except Exception:
        return {"structure_id": sid, "status": "parse_fail"}
    comps = components(*unit_cell_atoms(st))
    lig, cnt, errs, nsb = [], [], [], 0
    for syms, xyzs, touch in comps:
        if not (set(syms) & {"C", "N", "P"}) or len(syms) < 3:
            continue
        smi, stt = frag_smiles(syms, xyzs, touch)
        nsb += stt == "single_bond"
        if smi:
            (lig if touch else cnt).append(smi)
        else:
            errs.append(stt)
    return {"structure_id": sid,
            "ligand_smiles": "|".join(sorted(set(lig))),
            "counterion_smiles": "|".join(sorted(set(cnt))),
            "n_fragments": len(comps), "n_single_bond": nsb,
            "status": "ok" if (lig or cnt) else ("empty:" + ";".join(errs))}


def _worker(conn):
    RDLogger.DisableLog("rdApp.*")
    for sid in iter(conn.recv, None):
        try:
            conn.send(process_structure(sid))
        except Exception as e:
            conn.send({"structure_id": sid, "status": f"error:{type(e).__name__}"})


def run_pool(sids, nproc, timeout):
    """常驻 worker 逐个领任务；单结构超时只 kill 该 worker 并补一个新的
    （C++ 内卡死也能终止），其余任务不受影响。"""
    ctx = mp.get_context("fork")
    todo, rows, busy, last = list(sids), [], {}, -1

    def spawn():
        a, b = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(b,), daemon=True); p.start()
        return a, p

    idle = [spawn() for _ in range(min(nproc, len(todo)))]
    while todo or busy:
        while todo and idle:
            c, p = idle.pop(); sid = todo.pop(0)
            c.send(sid); busy[c] = (p, sid, time.time())
        for c in mp_conn.wait(list(busy), timeout=1.0):
            p, sid, _ = busy.pop(c)
            try:
                rows.append(c.recv()); idle.append((c, p))
            except EOFError:
                rows.append({"structure_id": sid, "status": "crash"}); idle.append(spawn())
        now = time.time()
        for c, (p, sid, t0) in list(busy.items()):
            if now - t0 > timeout:
                p.kill(); p.join(); busy.pop(c)
                rows.append({"structure_id": sid, "status": "timeout"})
                if todo:
                    idle.append(spawn())
        if len(rows) != last and (len(rows) % 200 == 0 or not (todo or busy)):
            last = len(rows); print(f"{len(rows)}/{len(sids)}", file=sys.stderr, flush=True)
    for c, p in idle:
        c.send(None)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="全部 CIF（默认 canonical）")
    ap.add_argument("--timeout", type=float, default=60, help="单结构超时秒数")
    args = ap.parse_args()
    if args.all:
        sids = [os.path.splitext(f)[0] for f in sorted(os.listdir(CIF_DIR))
                if f.endswith(".cif")]
    else:
        sids = sorted({r["structure_id"] for r in csv.DictReader(open(CANON))
                       if r["structure_id"]})
    rows = run_pool(sids, max(1, min(cpu_count() - 1, 8)), args.timeout)
    rows.sort(key=lambda r: r["structure_id"])
    fpv = []
    for r in rows:
        smis = [s for s in (r.get("ligand_smiles","") + "|" +
                            r.get("counterion_smiles","")).split("|") if s]
        bv = np.zeros(2048, np.int8)
        for s in smis:
            m = Chem.MolFromSmiles(s)
            if m:
                fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048)
                arr = np.zeros(2048, np.int8)
                DataStructs.ConvertToNumpyArray(fp, arr)
                bv |= arr
        fpv.append(";".join(map(str, bv.nonzero()[0][:64])))
    for r, v in zip(rows, fpv):
        r["fp_bits_head"] = v
    flds = ["structure_id","ligand_smiles","counterion_smiles","n_fragments","n_single_bond",
            "status","fp_bits_head"]
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flds); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(Counter(r["status"].split(":")[0] for r in rows))
    print("→", OUT, len(rows))


if __name__ == "__main__":
    main()
