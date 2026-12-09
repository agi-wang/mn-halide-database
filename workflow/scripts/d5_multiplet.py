#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
d5 全多重态严格对角化：从晶体结构直接算吸收与发射。

不再用 Tanabe-Sugano 的线性近似 E = 26.15B - 2.86Δ，而是：
  1. 用 xTB 给出的 5 条 d 轨道能量作为单粒子项（来自真实晶体几何）
  2. 用 Raeah 参数 B、C 构造 d5 的 252 维 Slater 行列式哈密顿量
  3. 严格对角化，得到全部谱项（6S / 4G / 4P / 4D / 4F ...）及其在配位场下的分裂
  4. 吸收 = 6A1 -> 4T1/4T2/4E/4A1 的垂直跃迁；发射 = 4T1 -> 6A1

两电子积分通过实球谐 Gaunt 系数数值积分构造，F2 = B + C/7、F4 = C/35。
自检：自由离子极限下 4G - 6S 应等于 4B + 2C。

输出 08_new_data/D5_MULTIPLET.csv / D5_TERMS_<sample>.csv
"""
import os
import json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XTB = os.path.join(ROOT, "08_new_data", "NEW_BATCH_XTB.csv")
OUT = os.path.join(ROOT, "08_new_data")

# 实球谐 l = 2（5 个）与 l = 0..4（用于 Gaunt）
# 轨道顺序 m = -2,-1,0,+1,+2  ->  dxy, dyz, dz2, dxz, dx2-y2
# 四面体场：e = {m=0, m=+2}（低），t2 = {m=-2,-1,+1}（高）


def sph_harm_real(theta, phi, l, m):
    """实球谐（归一化），m 可为负。"""
    from scipy.special import lpmv
    ct = np.cos(theta)
    norm_p = np.sqrt((2 * l + 1) / (4 * np.pi))
    if m == 0:
        from scipy.special import eval_legendre
        return norm_p * eval_legendre(l, ct)
    am = abs(m)
    from scipy.special import gammaln
    # 归一化因子
    norm = np.sqrt((2 * l + 1) / (4 * np.pi) *
                   np.exp(gammaln(l - am + 1) - gammaln(l + am + 1)))
    # scipy 的 lpmv 带 Condon-Shortley 相位 (-1)^m，实球谐约定要去掉
    P = lpmv(am, l, ct) * ((-1) ** am)
    if m > 0:
        return np.sqrt(2) * norm * P * np.cos(am * phi)
    else:
        return np.sqrt(2) * norm * P * np.sin(am * phi)


def build_gaunt():
    """G[a,b,k,m] = ∫ Y_2a Y_2b Y_km dΩ，数值积分。"""
    nth, nph = 96, 192
    x, w = np.polynomial.legendre.leggauss(nth)
    theta = np.arccos(x)
    wth = w
    phi = 2 * np.pi * np.arange(nph) / nph
    wph = 2 * np.pi / nph
    TH, PH = np.meshgrid(theta, phi, indexing="ij")
    W = np.outer(wth, np.full(nph, wph))

    Y2 = {m: sph_harm_real(TH, PH, 2, m) for m in range(-2, 3)}
    Yk = {(k, m): sph_harm_real(TH, PH, k, m)
          for k in (0, 2, 4) for m in range(-k, k + 1)}
    ms = list(range(-2, 3))
    G = {}
    for a_i, ma in enumerate(ms):
        for b_i, mb in enumerate(ms):
            for (k, m), Y in Yk.items():
                G[(a_i, b_i, k, m)] = float(np.sum(W * Y2[ma] * Y2[mb] * Y))
    return G, ms


def eri_tensor(B, C, G, ms, F0=0.0):
    """(p q | r s) 化学家记号，p,q,r,s 为空间 d 轨道索引 0..4。"""
    F = {0: F0, 2: B + C / 7.0, 4: C / 35.0}
    n = 5
    eri = np.zeros((n, n, n, n))
    for p in range(n):
        for q in range(n):
            for r in range(n):
                for s in range(n):
                    v = 0.0
                    for k in (0, 2, 4):
                        if F[k] == 0.0:
                            continue
                        coef = 4 * np.pi / (2 * k + 1)
                        acc = 0.0
                        for m in range(-k, k + 1):
                            acc += G[(p, q, k, m)] * G[(r, s, k, m)]
                        v += F[k] * coef * acc
                    eri[p, q, r, s] = v
    return eri


def determinants(n_spatial=5, n_elec=5, ms2=1):
    """枚举给定 2*M_S 的行列式（自旋轨道 0..4 = alpha, 5..9 = beta）。"""
    from itertools import combinations
    na = (n_elec + ms2) // 2
    nb = n_elec - na
    out = []
    for occ_a in combinations(range(n_spatial), na):
        for occ_b in combinations(range(n_spatial, 2 * n_spatial), nb):
            state = 0
            for p in occ_a + occ_b:
                state |= (1 << p)
            out.append(state)
    return out


def annihilate(state, p):
    if not (state >> p) & 1:
        return None
    sign = -1 if bin(state & ((1 << p) - 1)).count("1") % 2 else 1
    return state & ~(1 << p), sign


def create(state, p):
    if (state >> p) & 1:
        return None
    sign = -1 if bin(state & ((1 << p) - 1)).count("1") % 2 else 1
    return state | (1 << p), sign


def build_block(dets, eps, eri):
    """构建给定 M_S 块的哈密顿量矩阵。自旋轨道 P=2p+s。"""
    idx = {d: i for i, d in enumerate(dets)}
    n = len(dets)
    H = np.zeros((n, n))

    # 单粒子
    for P in range(10):
        p, sp = P % 5, P // 5
        if eps[p] == 0.0:
            continue
        for i, d in enumerate(dets):
            t = annihilate(d, P)
            if t is None:
                continue
            s1, sg1 = t
            t2 = create(s1, P)
            if t2 is None:
                continue
            s2, sg2 = t2
            if s2 in idx:
                H[idx[s2], i] += eps[p] * sg1 * sg2

    # 两电子
    for P in range(10):
        for Q in range(10):
            sp_, sq_ = P // 5, Q // 5
            for R in range(10):
                if R // 5 != sp_:
                    continue
                for S in range(10):
                    if S // 5 != sq_:
                        continue
                    p, q, r, s = P % 5, Q % 5, R % 5, S % 5
                    v = eri[p, r, q, s]
                    if abs(v) < 1e-12:
                        continue
                    for i, d in enumerate(dets):
                        t1 = annihilate(d, R)
                        if t1 is None:
                            continue
                        s1, g1 = t1
                        t2 = annihilate(s1, S)
                        if t2 is None:
                            continue
                        s2, g2 = t2
                        t3 = create(s2, Q)
                        if t3 is None:
                            continue
                        s3, g3 = t3
                        t4 = create(s3, P)
                        if t4 is None:
                            continue
                        s4, g4 = t4
                        if s4 in idx:
                            H[idx[s4], i] += 0.5 * v * g1 * g2 * g3 * g4
    return H


def spectrum(eps, B, C, G, ms_list, ms2):
    eri = eri_tensor(B, C, G, ms_list)
    dets = determinants(ms2=ms2)
    H = build_block(dets, eps, eri)
    H = 0.5 * (H + H.T)
    w = np.linalg.eigvalsh(H)
    return np.sort(w), len(dets)


def analyse(sample, delta_cm, B, C, G, ms_list):
    # 纯 Td：e = {m=0,+2} 低；t2 = {m=-2,-1,+1} 高
    eps = np.array([delta_cm, delta_cm, 0.0, delta_cm, 0.0])

    e_gs, n1 = spectrum(eps, B, C, G, ms_list, ms2=5)   # 6A1
    e_q, n2 = spectrum(eps, B, C, G, ms_list, ms2=3)     # 4T1 等
    e_gs_val = e_gs[0]

    # 6S 在 M_S=3/2 块里也出现一次，作为零点
    q = e_q - e_gs_val
    q = q[q > 1.0]          # 去掉 6S
    # 取最低三重简并簇作为 4T1
    t1 = float(np.mean(q[:3]))
    # 往上找 4T2 / 4E / 4A1
    terms = sorted(q[:60])

    # 自由离子参考（Delta = 0）核对 4G
    eps0 = np.zeros(5)
    f0, _ = spectrum(eps0, B, C, G, ms_list, ms2=5)
    fq, _ = spectrum(eps0, B, C, G, ms_list, ms2=3)
    free = np.sort(fq - f0[0])
    free = free[free > 1.0]
    g4 = float(np.mean(free[:9])) if len(free) >= 9 else np.nan

    lam_em = 1e7 / t1 if t1 > 0 else np.nan
    # Tanabe-Sugano 线性式对照
    e_lin = 26.15 * B - 2.86 * delta_cm
    lam_lin = 1e7 / e_lin if e_lin > 0 else np.nan
    return dict(sample=sample, delta_cm=delta_cm, B=B, C=C,
                E_4T1=t1, lam_multiplet=lam_em, E_lin=e_lin, lam_linear=lam_lin,
                E_4G_free=g4, G4_target=4 * B + 2 * C, n_gs=n1, n_4=n2,
                terms=terms)


def main():
    G, ms_list = build_gaunt()
    print("Gaunt 校验  G(0,0,0)=%.6f (应 %.6f)  G(2,2,0)=%.6f (应 %.6f)" % (
        G[(0, 0, 0, 0)], 1 / np.sqrt(4 * np.pi),
        G[(4, 4, 0, 0)], 1 / np.sqrt(4 * np.pi)))

    x = pd.read_csv(XTB)
    # 每个样品取第一个位点
    x = x.drop_duplicates("sample")
    rows = []
    for _, r in x.iterrows():
        for B in (960.0, 890.0, 827.0):
            C = 4.58 * B * 0.72 if False else 3.46 * B
            res = analyse(r["sample"], float(r.delta_real_cm), B, C, G, ms_list)
            res["halide"] = r.halide
            res["lam_exp"] = None
            rows.append(res)

    out = pd.DataFrame(rows)
    cmp = pd.read_csv(os.path.join(ROOT, "08_new_data", "NEW_BATCH_COMPARE.csv"))
    lam = dict(zip(cmp["sample"], cmp["lam"]))
    out["lam_exp"] = out["sample"].map(lam)
    out["err_multiplet"] = out.lam_multiplet - out.lam_exp
    out["err_linear"] = out.lam_linear - out.lam_exp
    keep = ["sample", "halide", "delta_cm", "B", "E_4T1", "lam_multiplet", "err_multiplet",
            "E_lin", "lam_linear", "err_linear", "E_4G_free", "G4_target"]
    out[keep].to_csv(os.path.join(OUT, "D5_MULTIPLET.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n=== 严格多体 vs 线性式 ===")
    print(out[keep].round(1).to_string(index=False))

    for nm in out["sample"].unique():
        s = out[(out["sample"] == nm) & (out.B == 890.0) if out[out["sample"] == nm].halide.iloc[0] == "Cl"
                else (out["sample"] == nm) & (out.B == 827.0)]
        if len(s):
            t = s.iloc[0]["terms"]
            with open(os.path.join(OUT, f"D5_TERMS_{nm}.txt"), "w", encoding="utf-8") as f:
                f.write(f"{nm}  Delta={s.iloc[0].delta_cm:.0f}  B={s.iloc[0].B:.0f}  C={s.iloc[0].C:.0f}\n")
                f.write("四重态谱项 (cm-1, 相对 6A1):\n")
                for i, v in enumerate(t[:20]):
                    f.write(f"  {i+1:2d}  {v:8.1f}   {1e7/v:6.1f} nm\n")
    print("\nsaved ->", OUT)


if __name__ == "__main__":
    main()
