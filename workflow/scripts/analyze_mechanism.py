#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_mechanism.py — 数据概览 + 机理洞察 + 机理特征机器学习。

数据：train_canonical_baseline.prepare() 的 canonical 观察集（同一准入口径）。
机理描述符（每结构，来自 all_cifs.json 的 Mn 位点 + CIF 计算的 Mn–Mn 最短距离）：
  mn_cn 配位数 · mn_tau4 四面体指数 · mn_angle_var 角方差 · mn_x_mean/sd Mn–配体键长
  mn_hal_frac · lig_Cl/Br/I（Mn 配位卤素组成）· mn_mn_min（能量迁移/浓度猝灭）
机器学习：10 个机理特征的 Ridge / XGB 与全特征 Ridge 基线，同一 LOGO 留论文/留家族
分组、按结构等权、固定超参；SHAP 依赖；在适用域内对全库结构给出发射峰预测（模型输出，
非测量）。
输出：04_models/mechanism_insights/{figures/*.png, metrics.csv, findings.json, index.html}
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_canonical_baseline as B
import extract_fragments_smiles as F
import gemmi

ROOT = B.ROOT
OUT = ROOT / "04_models/mechanism_insights"
MNMN = ROOT / "03_features/mn_mn_distance.csv"
SEED = B.SEED
HAL = ["F", "Cl", "Br", "I"]
MECH = ["mn_cn", "mn_tau4", "mn_angle_var", "mn_x_mean", "mn_x_sd", "mn_hal_frac",
        "lig_Cl", "lig_Br", "lig_I", "mn_mn_min"]
MECH_LABEL = {"mn_cn": "Mn 配位数", "mn_tau4": "τ4", "mn_angle_var": "角方差 σ²", "mn_x_mean": "Mn–L 平均键长",
              "mn_x_sd": "Mn–L 键长离散", "mn_hal_frac": "卤素配位占比", "lig_Cl": "配位 Cl 比例",
              "lig_Br": "配位 Br 比例", "lig_I": "配位 I 比例", "mn_mn_min": "最短 Mn–Mn 距离"}
XGB = dict(n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=2, subsample=0.8,
           colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=1, tree_method="hist")
CN_COLOR = {"CN4": "#2a9d8f", "CN5": "#e9c46a", "CN6": "#e76f51", "CN≥7*": "#9d0208", "其他": "#999"}
CN_ORDER = ["CN4", "CN5", "CN6", "CN≥7*"]
HAL_COLOR = {"Cl": "#52b788", "Br": "#bc6c25", "I": "#7b2cbf", "混合": "#888", "非卤素": "#bbb", "F": "#4cc9f0"}


# ------------------------------------------------------------ descriptors
def mn_mn_min(path):
    try:
        els, cart, M = F.unit_cell_atoms(gemmi.read_small_structure(str(ROOT / path)))
    except Exception:
        return path, np.nan
    mn = np.array([c for e, c in zip(els, cart) if e == "Mn"])
    if not len(mn):
        return path, np.nan
    sup, _ = F._images(mn, M)
    d, _ = cKDTree(sup).query(mn, k=2)
    return path, float(d[:, 1].min())


def wavg(pairs):
    v = [a for a, w in pairs]; w = [w for a, w in pairs]
    return float(np.average(v, weights=w)) if pairs and sum(w) > 0 else (float(np.mean(v)) if pairs else np.nan)


def library_table():
    raw = [r for r in json.loads((B.SCREEN / "all_cifs.json").read_text())
           if r["path"].startswith("01_structures/cifs/") and any(s["element"] == "Mn" for s in r.get("metal_sites") or [])]
    rows = []
    for r in raw:
        sites = [s for s in r["metal_sites"] if s["element"] == "Mn"]
        occ = np.array([s["occupancy"] for s in sites], float)
        lig = {}
        for s in sites:
            for e, n in (s.get("ligand_elements") or {}).items():
                lig[e] = lig.get(e, 0) + n * s["occupancy"]
        tot = sum(lig.values())
        bl = [(d, s["occupancy"]) for s in sites for d in s["bond_lengths_A"]]
        t4 = [(s["tau4"], s["occupancy"]) for s in sites if s.get("tau4") is not None]
        av = [(s["angle_variance_sum_over_5_deg2"], s["occupancy"]) for s in sites if s.get("angle_variance_sum_over_5_deg2") is not None]
        cn = wavg([(s["coordination_proxy"], s["occupancy"]) for s in sites])
        hx = {h: lig.get(h, 0) / tot if tot else 0.0 for h in HAL}
        top = max(HAL, key=lambda h: hx[h])
        xm = wavg(bl)
        rows.append(dict(structure_key=r["geometry_key"], path=r["path"], structure_id=Path(r["path"]).stem, mn_cn=cn,
                         mn_tau4=wavg(t4), mn_angle_var=wavg(av),
                         mn_x_mean=xm, mn_x_sd=np.sqrt(wavg([((d - xm) ** 2, w) for d, w in bl])),
                         mn_hal_frac=sum(hx.values()), lig_Cl=hx["Cl"], lig_Br=hx["Br"], lig_I=hx["I"],
                         halide=("非卤素" if sum(hx.values()) == 0 else top if hx[top] >= .75 * sum(hx.values()) else "混合")))
    lib = pd.DataFrame(rows).drop_duplicates("structure_key")
    cache = pd.read_csv(MNMN) if MNMN.exists() else pd.DataFrame(columns=["path", "mn_mn_min"])
    todo = sorted(set(lib.path) - set(cache.path))
    if todo:
        with Pool(max(1, os.cpu_count() - 1)) as pool:
            new = pd.DataFrame(pool.imap_unordered(mn_mn_min, todo, chunksize=8), columns=["path", "mn_mn_min"])
        cache = pd.concat([cache, new]).drop_duplicates("path")
        cache.to_csv(MNMN, index=False)
    lib = lib.merge(cache, on="path", how="left")
    lib["cn_class"] = np.select([lib.mn_cn.round() == 4, lib.mn_cn.round() == 5, lib.mn_cn.round() == 6, lib.mn_cn.round() >= 7],
                               ["CN4", "CN5", "CN6", "CN≥7*"], "其他")
    return lib


# ------------------------------------------------------------ statistics
def struct_level(frame, prop):
    d = frame[frame.property == prop]
    return d.groupby("structure_key").agg(target=("target", "median"), **{k: (k, "first") for k in MECH + ["cn_class", "halide", "family_label"]})


def spearman_ci(x, y, n=2000):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 6 or np.std(x) == 0:
        return np.nan, (np.nan, np.nan), len(x)
    rng = np.random.default_rng(SEED)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    return float(spearmanr(x, y)[0]), tuple(np.quantile(bs, [.025, .975])), len(x)


def mech_model(kind):
    if kind == "xgb":
        return XGBRegressor(**XGB)
    return B.estimator("ridge", MECH, [])


def fit(kind, tr):
    w = B.structure_weights(tr)
    m = mech_model(kind)
    if kind == "xgb":
        m.fit(tr[MECH], tr.target, sample_weight=w)
    else:
        m.fit(tr[MECH], tr.target, model__sample_weight=w)
    return m


def cv(frame, num, cats):
    metrics, oof = [], []
    for prop in B.PROPERTIES:
        sub = frame[frame.property == prop].reset_index(drop=True)
        for protocol in ["paper", "family"]:
            g = sub["paper_group" if protocol == "paper" else "family_group"]
            out = {k: np.full(len(sub), np.nan) for k in ["training_mean", "ridge_full", "ridge_mech", "xgb_mech"]}
            for tr, te in LeaveOneGroupOut().split(sub, groups=g):
                a, b = sub.iloc[tr], sub.iloc[te]
                out["training_mean"][te] = np.average(a.target, weights=B.structure_weights(a))
                _, out["ridge_full"][te] = B.fit_predict("ridge", a, b, num, cats)
                out["ridge_mech"][te] = fit("ridge", a).predict(b[MECH])
                out["xgb_mech"][te] = fit("xgb", a).predict(b[MECH])
            for k, p in out.items():
                metrics.append(dict(task=prop, protocol=protocol, model=k, n=len(sub), unit=sub.unit.iloc[0],
                                    **B.score(sub, sub.target.to_numpy(), p),
                                    **B.bootstrap(sub, sub.target.to_numpy(), p, out["training_mean"], g.name)))
                oof += [dict(task=prop, protocol=protocol, model=k, structure_key=s, actual=t, predicted=q)
                        for s, t, q in zip(sub.structure_key, sub.target, p)]
            print(prop, protocol, {k: round(m["mae"], 2) for k, m in zip(out, metrics[-4:])}, flush=True)
    return pd.DataFrame(metrics), pd.DataFrame(oof)


# ------------------------------------------------------------ figures
def style():
    plt.rcParams.update({"font.family": "Arial Unicode MS", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "#fffdf8", "axes.facecolor": "#fffdf8",
                         "axes.titlesize": 10.5})


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / "figures" / name, dpi=150); plt.close(fig)


def strip(ax, df, cat, val, order, colors, hue=None, hue_colors=None):
    rng = np.random.default_rng(1)
    for i, c in enumerate(order):
        s = df[df[cat] == c]
        if not len(s):
            continue
        ax.boxplot(s[val], positions=[i], widths=.5, showfliers=False, medianprops=dict(color="k"),
                   boxprops=dict(color="#666"), whiskerprops=dict(color="#666"), capprops=dict(color="#666"))
        col = [hue_colors.get(h, "#999") for h in s[hue]] if hue else colors[c]
        ax.scatter(i + rng.uniform(-.18, .18, len(s)), s[val], s=26, c=col, edgecolor="white", lw=.5, zorder=3)
        ax.text(i, ax.get_ylim()[1] if False else s[val].max(), f" n={len(s)}", fontsize=8, va="bottom", ha="center")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order)


def fig_overview(frame, lib):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    e = struct_level(frame, "emission_nm")
    for c in CN_ORDER + ["其他"]:
        s = e[e.cn_class == c].target
        if len(s):
            ax[0, 0].hist(s, bins=np.arange(430, 700, 10), alpha=.75, color=CN_COLOR[c], label=f"{c} (n={len(s)})")
    ax[0, 0].set_title("发射峰分布（结构中位数）：绿/红双峰"); ax[0, 0].set_xlabel("nm"); ax[0, 0].legend(frameon=False)
    p = struct_level(frame, "plqy_pct")
    ax[0, 1].hist(p.target, bins=np.arange(0, 105, 5), color="#457b9d")
    ax[0, 1].set_title(f"PLQY 分布（n={len(p)} 结构）"); ax[0, 1].set_xlabel("%")
    t = struct_level(frame, "lifetime")
    ax[0, 2].hist(t.target, bins=20, color="#6d597a"); ax[0, 2].set_xlabel("log10(寿命 / s)")
    ax[0, 2].set_title(f"PL 寿命分布（n={len(t)} 结构；-3 = 1 ms）")
    cnt = frame.groupby(["family_label", "property"]).size().unstack(fill_value=0)
    cnt = cnt.loc[cnt.sum(1).sort_values().index]
    left = np.zeros(len(cnt))
    for prop, col in zip(B.PROPERTIES, ["#e76f51", "#457b9d", "#6d597a", "#e9c46a"]):
        if prop in cnt:
            ax[1, 0].barh(cnt.index, cnt[prop], left=left, color=col, label=B.NAMES[prop]); left += cnt[prop].to_numpy()
    ax[1, 0].legend(frameon=False, fontsize=8); ax[1, 0].set_title("各化学家族观察数"); ax[1, 0].tick_params(axis="y", labelsize=8)
    h = lib[lib.mn_hal_frac > 0].groupby(["cn_class", "halide"]).size().unstack(fill_value=0)
    h = h.reindex(index=CN_ORDER + ["其他"], columns=[c for c in ["Cl", "Br", "I", "F", "混合"] if c in h.columns], fill_value=0)
    im = ax[1, 1].imshow(np.log10(h.to_numpy() + 1), cmap="YlOrBr")
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            ax[1, 1].text(j, i, h.iat[i, j], ha="center", va="center", fontsize=9)
    ax[1, 1].set_xticks(range(h.shape[1])); ax[1, 1].set_xticklabels(h.columns); ax[1, 1].set_yticks(range(len(h))); ax[1, 1].set_yticklabels(h.index)
    ax[1, 1].set_title(f"全库含卤素配位 Mn 结构：配位数 × 卤素（{int(h.to_numpy().sum())}）")
    tr = set(frame.structure_key)
    l = lib[lib.mn_mn_min.notna()]
    ax[1, 2].hist(l.mn_mn_min.clip(upper=14), bins=56, color="#ccc", label=f"全库 ({len(l)})", density=True)
    ax[1, 2].hist(l[l.structure_key.isin(tr)].mn_mn_min.clip(upper=14), bins=28, color="#e76f51", alpha=.7, label="训练集", density=True)
    ax[1, 2].set_xlabel("最短 Mn–Mn 距离 / Å（>14 截断）"); ax[1, 2].legend(frameon=False); ax[1, 2].set_title("训练集覆盖：Mn–Mn 距离（全库 vs 训练集）")
    save(fig, "fig1_overview.png")


def fig_mechanism(frame, stats):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    e = struct_level(frame, "emission_nm").reset_index()
    strip(ax[0, 0], e, "cn_class", "target", CN_ORDER, CN_COLOR, "halide", HAL_COLOR)
    for k, c in HAL_COLOR.items():
        if k in set(e.halide):
            ax[0, 0].scatter([], [], c=c, label=k)
    ax[0, 0].legend(frameon=False, fontsize=8, title="配位卤素")
    ax[0, 0].set_ylabel("发射峰 / nm"); ax[0, 0].set_title("① 配位场：四面体 → 绿光，八面体 → 红光\n（⁴T₁→⁶A₁ 随 10Dq 增大红移；*CN≥7 为截断敏感接触计数）")
    for c in CN_ORDER:
        s = e[e.cn_class == c]
        ax[0, 1].scatter(s.mn_x_mean, s.target, c=CN_COLOR[c], s=30, edgecolor="white", label=c)
    r, ci, n = stats["emission_nm"]["mn_x_mean"]
    ax[0, 1].set_xlabel("Mn–L 平均键长 / Å"); ax[0, 1].set_ylabel("发射峰 / nm"); ax[0, 1].legend(frameon=False)
    ax[0, 1].set_title(f"② 键长与发射：ρ={r:.2f} [{ci[0]:.2f},{ci[1]:.2f}] n={n}\n（与配位数强共线，需看 CN 内部）")
    s4 = e[e.cn_class == "CN4"]
    for h in ["Cl", "Br", "I", "混合"]:
        q = s4[s4.halide == h]
        if len(q):
            ax[0, 2].scatter(q.mn_tau4, q.target, c=HAL_COLOR[h], s=30, edgecolor="white", label=f"{h} ({len(q)})")
    r4, ci4, n4 = spearman_ci(s4.mn_tau4.to_numpy(float), s4.target.to_numpy(float))
    ax[0, 2].legend(frameon=False, fontsize=8); ax[0, 2].set_xlabel("τ4（1 = 理想四面体）"); ax[0, 2].set_ylabel("发射峰 / nm")
    ax[0, 2].set_title(f"③ 仅 CN4：四面体畸变 vs 发射\nρ={r4:.2f} [{ci4[0]:.2f},{ci4[1]:.2f}] n={n4}")
    p = struct_level(frame, "plqy_pct").reset_index()
    for c in CN_ORDER + ["其他"]:
        q = p[p.cn_class == c]
        if len(q):
            ax[1, 0].scatter(q.mn_mn_min, q.target, c=CN_COLOR[c], s=34, edgecolor="white", label=c)
    pp = p.dropna(subset=["mn_mn_min"]).sort_values("mn_mn_min")
    bins = np.quantile(pp.mn_mn_min, np.linspace(0, 1, 6))
    mids = [(pp[(pp.mn_mn_min >= a) & (pp.mn_mn_min <= b)]) for a, b in zip(bins[:-1], bins[1:])]
    ax[1, 0].plot([m.mn_mn_min.median() for m in mids], [m.target.median() for m in mids], "k-o", ms=4, lw=1.2, label="分位箱中位数")
    r, ci, n = stats["plqy_pct"]["mn_mn_min"]
    p4 = p[p.cn_class == "CN4"]
    r4, ci4, n4 = spearman_ci(p4.mn_mn_min.to_numpy(float), p4.target.to_numpy(float))
    ax[1, 0].axvspan(0, 6, color="#e63946", alpha=.06)
    ax[1, 0].set_xlabel("最短 Mn–Mn 距离 / Å"); ax[1, 0].set_ylabel("PLQY / %"); ax[1, 0].legend(frameon=False, fontsize=8)
    ax[1, 0].set_title(f"④ 浓度猝灭：全部 ρ={r:.2f} [{ci[0]:.2f},{ci[1]:.2f}] n={n}\n仅 CN4 ρ={r4:.2f} [{ci4[0]:.2f},{ci4[1]:.2f}] n={n4}（阴影 <6 Å）")
    t = struct_level(frame, "lifetime").reset_index()
    strip(ax[1, 1], t, "cn_class", "target", CN_ORDER, CN_COLOR)
    ax[1, 1].axhline(-3, ls=":", c="#888"); ax[1, 1].set_ylabel("log10(寿命 / s)")
    ax[1, 1].set_title("⑤ 寿命 vs 配位数：CN4 集中在 ~0.1–3 ms（自旋禁阻 d–d）\nCN≥5 样本过少且混入短寿命成分，不足以下结论")
    q = struct_level(frame, "plqy_pct").reset_index()
    strip(ax[1, 2], q, "cn_class", "target", CN_ORDER, CN_COLOR)
    ax[1, 2].set_ylabel("PLQY / %"); ax[1, 2].set_title("⑥ PLQY vs 配位数")
    save(fig, "fig2_mechanism.png")


def fig_corr(stats):
    props = [p for p in B.PROPERTIES]
    R = np.array([[stats[p][f][0] for p in props] for f in MECH])
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    for i, f in enumerate(MECH):
        for j, p in enumerate(props):
            r, ci, n = stats[p][f]
            if np.isfinite(r):
                sig = ci[0] > 0 or ci[1] < 0
                ax.text(j, i, f"{r:.2f}{'*' if sig else ''}\nn={n}", ha="center", va="center", fontsize=8,
                        fontweight="bold" if sig else "normal", color="k")
    ax.set_xticks(range(len(props))); ax.set_xticklabels([B.NAMES[p] for p in props])
    ax.set_yticks(range(len(MECH))); ax.set_yticklabels([MECH_LABEL[f] for f in MECH])
    fig.colorbar(im, ax=ax, label="Spearman ρ（结构中位数）")
    ax.set_title("机理描述符 × 光学性质：Spearman ρ\n* = 结构 bootstrap 95% 区间不含 0（单变量、未校正多重比较）")
    save(fig, "fig3_correlation.png")


def fig_ml(metrics, shap):
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 4)
    names = {"training_mean": "训练均值", "ridge_full": "Ridge 全特征基线", "ridge_mech": "Ridge 10 个机理特征", "xgb_mech": "XGB 10 个机理特征"}
    cols = {"training_mean": "#b9b2a6", "ridge_full": "#6d8fb3", "ridge_mech": "#2a9d8f", "xgb_mech": "#e76f51"}
    for j, prop in enumerate(["emission_nm", "plqy_pct"]):
        a = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        for i, protocol in enumerate(["paper", "family"]):
            mm = metrics[(metrics.task == prop) & (metrics.protocol == protocol)]
            for k, (_, m) in enumerate(mm.iterrows()):
                x = i * 5 + k
                a.bar(x, m.mae, color=cols[m.model], label=names[m.model] if i == 0 else None)
                a.errorbar(x, m.mae, yerr=[[m.mae - m.mae_ci95[0]], [m.mae_ci95[1] - m.mae]], c="k", capsize=3, lw=.8)
                a.text(x, m.mae_ci95[1], f"{m.mae:.1f}", ha="center", va="bottom", fontsize=8)
        a.set_xticks([1.5, 6.5]); a.set_xticklabels(["留论文", "留家族"]); a.set_ylabel(f"MAE ({mm.unit.iloc[0]})")
        a.set_title(f"{B.NAMES[prop]}：仅用 10 个机理特征 vs 全特征（误差棒=组 bootstrap 95%）"); a.legend(frameon=False, fontsize=8)
    for k, (prop, feat) in enumerate([("emission_nm", "mn_cn"), ("emission_nm", "mn_x_mean"), ("plqy_pct", "mn_mn_min"), ("plqy_pct", "mn_tau4")]):
        a = fig.add_subplot(gs[1, k])
        X, C = shap[prop]
        i = MECH.index(feat)
        a.scatter(X[feat], C[:, i], s=24, c=X["mn_cn"], cmap="viridis", edgecolor="white", lw=.4)
        a.axhline(0, c="#888", lw=.6)
        a.set_xlabel(MECH_LABEL[feat]); a.set_ylabel(f"SHAP 对{B.NAMES[prop]}贡献")
        a.set_title(f"SHAP 依赖：{MECH_LABEL[feat]} → {B.NAMES[prop]}\n（颜色=配位数；全量拟合，描述性）")
    save(fig, "fig4_ml_mechanism.png")


def fig_library(lib, frame, pred, dom):
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.8))
    d = lib[dom]
    for c in CN_ORDER:
        s = pred[dom & (lib.cn_class == c)]
        if len(s):
            ax[0].hist(s, bins=np.arange(450, 680, 6), alpha=.7, color=CN_COLOR[c], label=f"{c} ({len(s)})")
    ax[0].set_xlabel("XGB 预测发射峰 / nm"); ax[0].legend(frameon=False)
    ax[0].set_title(f"全库适用域内 {dom.sum()} 个结构的发射峰预测（模型输出，非测量）")
    for h in ["Cl", "Br", "I", "混合"]:
        m = dom & (lib.halide == h)
        ax[1].scatter(lib.mn_mn_min[m].clip(upper=14), pred[m], s=6, alpha=.5, c=HAL_COLOR[h], label=f"{h} ({m.sum()})")
    ax[1].set_xlabel("最短 Mn–Mn / Å"); ax[1].set_ylabel("预测发射峰 / nm"); ax[1].legend(frameon=False, markerscale=3)
    ax[1].set_title("预测 vs Mn–Mn（按卤素）")
    ax[2].bar(["全库含 Mn", "卤素配位\n且有几何", "适用域内"], [len(lib), int(lib.mn_hal_frac.gt(0).sum()), int(dom.sum())],
              color=["#ccc", "#999", "#e76f51"])
    for i, v in enumerate([len(lib), int(lib.mn_hal_frac.gt(0).sum()), int(dom.sum())]):
        ax[2].text(i, v, str(v), ha="center", va="bottom")
    ax[2].set_title("适用域：每个机理特征落在训练集 [1%, 99%] 分位范围内\n且配位数类别在训练集中出现过")
    save(fig, "fig5_library_prediction.png")


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    style()
    frame, num, cats = B.prepare()
    lib = library_table()
    frame = frame.merge(lib[["structure_key"] + MECH + ["cn_class", "halide"]], on="structure_key", how="left")
    print("training structures lacking mechanism row:", frame[frame.mn_cn.isna()].structure_id.unique().tolist())
    stats = {}
    for prop in B.PROPERTIES:
        s = struct_level(frame, prop)
        stats[prop] = {f: spearman_ci(s[f].to_numpy(float), s.target.to_numpy(float)) for f in MECH}
    metrics, oof = cv(frame, num, cats)
    shap = {}
    for prop in ["emission_nm", "plqy_pct"]:
        sub = frame[frame.property == prop].reset_index(drop=True)
        m = fit("xgb", sub)
        shap[prop] = (sub[MECH], m.get_booster().predict(xgboost.DMatrix(sub[MECH]), pred_contribs=True)[:, :-1])
    em = frame[frame.property == "emission_nm"].reset_index(drop=True)
    model = fit("xgb", em)
    lo, hi = em[MECH].quantile(.01), em[MECH].quantile(.99)
    dom = (lib.mn_hal_frac > 0) & lib.cn_class.isin(set(em.cn_class))
    for f in MECH:
        dom &= lib[f].between(lo[f], hi[f]) | (lib[f].isna() & em[f].isna().any())
    pred = pd.Series(model.predict(lib[MECH]), index=lib.index)
    lib.assign(pred_emission_nm=pred.where(dom), in_domain=dom).drop(columns=["path"]).to_csv(OUT / "library_mechanism_features.csv", index=False)
    fig_overview(frame, lib); fig_mechanism(frame, stats); fig_corr(stats); fig_ml(metrics, shap); fig_library(lib, frame, pred, dom)
    metrics.to_csv(OUT / "metrics.csv", index=False); oof.to_csv(OUT / "oof_predictions.csv", index=False)
    e = struct_level(frame, "emission_nm")
    find = dict(
        emission_by_cn={c: dict(median=float(e[e.cn_class == c].target.median()), n=int((e.cn_class == c).sum())) for c in CN_ORDER},
        spearman={p: {f: dict(rho=v[0], ci95=v[1], n=v[2]) for f, v in d.items()} for p, d in stats.items()},
        cv_mae={f"{r.task}|{r.protocol}|{r.model}": dict(mae=r.mae, ci95=r.mae_ci95) for r in metrics.itertuples()},
        library=dict(n_mn=len(lib), n_halide=int(lib.mn_hal_frac.gt(0).sum()), n_domain=int(dom.sum()),
                     pred_median_by_cn={c: float(pred[dom & (lib.cn_class == c)].median()) for c in CN_ORDER if (dom & (lib.cn_class == c)).any()}))
    (OUT / "findings.json").write_text(json.dumps(find, ensure_ascii=False, indent=1, default=float))
    figs = ["fig1_overview", "fig2_mechanism", "fig3_correlation", "fig4_ml_mechanism", "fig5_library_prediction"]
    (OUT / "index.html").write_text("<!doctype html><meta charset=utf-8><title>Mn 卤化物：数据与机理洞察</title>"
        "<style>body{font-family:-apple-system,'PingFang SC',sans-serif;max-width:1500px;margin:24px auto;background:#fffdf8}"
        "img{width:100%;margin:10px 0 28px}</style><h1>Mn 卤化物：数据概览 · 机理洞察 · 机理特征机器学习</h1>"
        "<p>canonical 观察集（与基线同一准入）；相关为结构中位数 Spearman + 结构 bootstrap；ML 为留论文/留家族 LOGO、固定超参；"
        "全库预测为适用域内模型输出，非测量。</p>" + "".join(f'<img src="figures/{f}.png">' for f in figs))
    print(json.dumps(find["emission_by_cn"], ensure_ascii=False), json.dumps(find["library"], ensure_ascii=False))
    print("→", OUT)


if __name__ == "__main__":
    main()
