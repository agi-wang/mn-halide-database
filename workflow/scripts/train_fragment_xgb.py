#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_fragment_xgb.py — 有机碎片特征（阳离子/配体 SMILES）对 canonical
基线的增量评估 + 可视化。

与 train_canonical_baseline.py 完全同一口径：同一观察集、同一 paper/family
传递并集 LOGO 分组、按结构等权、固定超参无调参、OOF 组 bootstrap 置信区间。
新增特征只来自 03_features/fragment_smiles.csv（与目标无关）：
  - frag_*：RDKit 描述符（最大阳离子的重原子数/MW/可旋转键/TPSA/N–H 供体/
    芳环/Fsp3/电荷，阳离子类别，Mn 配位有机配体描述符）
  - fp_*：Morgan r=2 1024 位并集，仅保留在全库（3,961 结构，无目标）出现率
    2%–98% 的位
输出：04_models/fragment_xgb/{metrics.csv,oof_predictions.csv,shap_top.csv,
      figures/*.svg,index.html}
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors
from sklearn.compose import ColumnTransformer
from sklearn.manifold import TSNE
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_canonical_baseline as B

RDLogger.DisableLog("rdApp.*")
ROOT = B.ROOT
FRAG = ROOT / "03_features/fragment_smiles.csv"
OUT = ROOT / "04_models/fragment_xgb"
SEED = B.SEED
NBITS = 1024
XGB = dict(n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=2,
           subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, random_state=SEED,
           n_jobs=1, tree_method="hist")
MODELS = {  # name: (learner, feature set)
    "training_mean": ("mean", "base"),
    "ridge_base": ("ridge", "base"),
    "ridge_frag": ("ridge", "base+desc"),
    "xgb_base": ("xgb", "base"),
    "xgb_desc": ("xgb", "base+desc"),
    "xgb_desc_fp": ("xgb", "base+desc+fp"),
    "xgb_frag_only": ("xgb", "desc+fp"),
}
LABEL = {"training_mean": "训练均值", "ridge_base": "Ridge 基线", "ridge_frag": "Ridge +碎片描述符",
         "xgb_base": "XGB 基线", "xgb_desc": "XGB +碎片描述符", "xgb_desc_fp": "XGB +描述符+指纹",
         "xgb_frag_only": "XGB 仅碎片"}
COLOR = {"training_mean": "#b9b2a6", "ridge_base": "#6d8fb3", "ridge_frag": "#2f5f8f",
         "xgb_base": "#e0a458", "xgb_desc": "#c8553d", "xgb_desc_fp": "#8c2f39", "xgb_frag_only": "#6a994e"}


def mols(field):
    return [m for m in (Chem.MolFromSmiles(s) for s in str(field or "").split("|") if s and s != "nan") if m]


def cation_class(ms):
    pats = {"phosphonium": "[P+;X4]", "pyridinium_like": "[n+,N+;a]", "quaternary_ammonium": "[N+;X4;H0]",
            "protonated_amine": "[N+;!H0;!a]", "amidinium": "[NX3]C=[N+]"}
    for k, p in pats.items():
        q = Chem.MolFromSmarts(p)
        if any(m.HasSubstructMatch(q) for m in ms):
            return k
    return "other" if ms else "none"


def describe(row):
    cats, ligs = mols(row.counterion_smiles), mols(row.ligand_smiles)
    d = {"frag_resolved": float(row.status == "ok"), "frag_n_cation_species": len(cats),
         "frag_single_bond_frac": float(row.n_single_bond or 0) / max(1, len(cats) + len(ligs))}
    big = max(cats, key=lambda m: m.GetNumHeavyAtoms()) if cats else None
    for pre, m in (("frag_cat", big), ("frag_lig", max(ligs, key=lambda m: m.GetNumHeavyAtoms()) if ligs else None)):
        if m is None:
            continue
        d.update({f"{pre}_heavy": m.GetNumHeavyAtoms(), f"{pre}_mw": Descriptors.MolWt(m),
                  f"{pre}_rotb": rdMolDescriptors.CalcNumRotatableBonds(m), f"{pre}_tpsa": rdMolDescriptors.CalcTPSA(m),
                  f"{pre}_hdonor": Lipinski.NumHDonors(m), f"{pre}_arom_rings": rdMolDescriptors.CalcNumAromaticRings(m),
                  f"{pre}_fsp3": rdMolDescriptors.CalcFractionCSP3(m), f"{pre}_charge": Chem.GetFormalCharge(m)})
    d["frag_lig_present"] = float(bool(ligs))
    d["frag_lig_phosphoryl"] = float(any(m.HasSubstructMatch(Chem.MolFromSmarts("[P]~[OX1]")) for m in ligs))
    cls = cation_class(cats)
    for k in ["phosphonium", "pyridinium_like", "quaternary_ammonium", "protonated_amine", "amidinium", "other"]:
        d[f"frag_cls_{k}"] = float(cls == k)
    return d, cls


def fingerprint(row, info=None):
    bv = np.zeros(NBITS, np.uint8)
    for m in mols(row.ligand_smiles) + mols(row.counterion_smiles):
        bi = {}
        fp = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=NBITS, bitInfo=bi)
        bv[list(fp.GetOnBits())] = 1
        if info is not None:
            for b, envs in bi.items():
                if b not in info:
                    a, r = envs[0]
                    env = Chem.FindAtomEnvironmentOfRadiusN(m, r, a)
                    amap = {}
                    sub = Chem.PathToSubmol(m, env, atomMap=amap) if r else None
                    info[b] = Chem.MolToSmiles(sub) if sub is not None and sub.GetNumAtoms() else m.GetAtomWithIdx(a).GetSymbol()
    return bv


def fragment_table():
    lib = pd.read_csv(FRAG, dtype={"structure_id": str}, keep_default_na=False)
    ok = lib[lib.status == "ok"].reset_index(drop=True)
    info = {}
    fps = np.array([fingerprint(r, info) for r in ok.itertuples()])
    freq = fps.mean(0)
    keep = np.where((freq >= 0.02) & (freq <= 0.98))[0]
    desc, cls = zip(*[describe(r) for r in lib.itertuples()])
    tab = pd.DataFrame(list(desc), index=lib.structure_id)
    fpmap = dict(zip(ok.structure_id, fps[:, keep]))
    fpcols = [f"fp_{b}" for b in keep]
    fpm = np.array([fpmap.get(s, np.full(len(keep), np.nan)) for s in lib.structure_id], float)
    tab = pd.concat([tab, pd.DataFrame(fpm, index=lib.structure_id, columns=fpcols)], axis=1)
    tab["cation_class"] = cls
    return tab, fpcols, {f"fp_{b}": info.get(b, "") for b in keep}, (ok, fps, freq)


def feature_lists(num, cats, desc, fp):
    return {"base": (num, cats), "base+desc": (num + desc, cats),
            "base+desc+fp": (num + desc + fp, cats), "desc+fp": (desc + fp, [])}


def make_model(learner, num, cats):
    if learner in ("mean", "ridge"):
        return B.estimator("training_mean" if learner == "mean" else "ridge", num, cats)
    tr = [("num", "passthrough", num)] + ([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)] if cats else [])
    return Pipeline([("preprocess", ColumnTransformer(tr)), ("model", XGBRegressor(**XGB))])


def fit_predict(learner, num, cats, train, test):
    m = make_model(learner, num, cats)
    w = B.structure_weights(train)
    if learner == "mean":
        m.fit(np.zeros((len(train), 1)), train.target, sample_weight=w)
        return m.predict(np.zeros((len(test), 1)))
    m.fit(train[num + cats], train.target, model__sample_weight=w)
    p = m.predict(test[num + cats])
    if not np.isfinite(p).all():
        raise ValueError("nonfinite prediction")
    return p


def run_fold(task, protocol, fold, tr, te, frame, fsets):
    train, test = frame.iloc[tr], frame.iloc[te]
    overlap = {k: set(train[k]) & set(test[k]) for k in ["paper_doi", "structure_key", "family_id"]}
    if overlap["paper_doi"] or overlap["structure_key"] or (protocol == "family" and overlap["family_id"]):
        raise ValueError(f"group leakage {task} {protocol} {fold}")
    return te, {name: fit_predict(lr, *fsets[fs], train, test) for name, (lr, fs) in MODELS.items()}


def evaluate(frame, task, fsets):
    jobs, meta = [], []
    for protocol in ["paper", "family"]:
        gcol = "paper_group" if protocol == "paper" else "family_group"
        for fold, (tr, te) in enumerate(LeaveOneGroupOut().split(frame, groups=frame[gcol]), 1):
            jobs.append(delayed(run_fold)(task, protocol, fold, tr, te, frame, fsets))
            meta.append((protocol, fold))
    res = Parallel(n_jobs=-2)(jobs)
    metrics, preds = [], []
    for protocol in ["paper", "family"]:
        gcol = "paper_group" if protocol == "paper" else "family_group"
        out = {n: np.full(len(frame), np.nan) for n in MODELS}
        for (pr, fold), (te, p) in zip(meta, res):
            if pr != protocol:
                continue
            for n in MODELS:
                out[n][te] = p[n]
        truth = frame.target.to_numpy()
        for n, p in out.items():
            if not np.isfinite(p).all():
                raise ValueError("OOF incomplete")
            metrics.append(dict(task=task, protocol=protocol, model=n, feature_set=MODELS[n][1],
                                n_observations=len(frame), n_structures=frame.structure_key.nunique(),
                                n_validation_groups=frame[gcol].nunique(), unit=frame.unit.iloc[0],
                                **B.score(frame, truth, p), **B.bootstrap(frame, truth, p, out["training_mean"], gcol)))
            preds += [dict(task=task, protocol=protocol, model=n, measurement_id=r.measurement_id, structure_id=r.structure_id,
                           family_id=r.family_id, family_label=r.family_label, actual=float(t), predicted=float(q))
                      for r, t, q in zip(frame.itertuples(), truth, p)]
        print(task, protocol, [(m["model"], round(m["mae"], 2)) for m in metrics if m["protocol"] == protocol], flush=True)
    return metrics, preds


def shap_top(frame, fsets, fpinfo, k=20):
    num, cats = fsets["base+desc+fp"]
    m = make_model("xgb", num, cats)
    m.fit(frame[num + cats], frame.target, model__sample_weight=B.structure_weights(frame))
    X = m.named_steps["preprocess"].transform(frame[num + cats])
    names = [n.split("__", 1)[1] for n in m.named_steps["preprocess"].get_feature_names_out()]
    contrib = m.named_steps["model"].get_booster().predict(__import__("xgboost").DMatrix(X), pred_contribs=True)[:, :-1]
    imp = np.abs(contrib).mean(0)
    order = np.argsort(imp)[::-1][:k]
    return [dict(feature=names[i], mean_abs_shap=float(imp[i]),
                 direction=float(pd.Series(X[:, i]).corr(pd.Series(contrib[:, i]))) if np.nanstd(X[:, i]) > 0 else 0.0,
                 substructure=fpinfo.get(names[i], "")) for i in order]


# ---------------------------------------------------------------- figures
def style():
    plt.rcParams.update({"font.family": "Arial Unicode MS", "font.size": 10, "svg.fonttype": "none",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#fffdf8", "axes.facecolor": "#fffdf8"})


def fig_mae(metrics, folder):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for j, prop in enumerate(B.PROPERTIES):
        for i, protocol in enumerate(["paper", "family"]):
            ax = axes[i, j]
            mm = [m for m in metrics if m["task"] == prop and m["protocol"] == protocol]
            names = [m["model"] for m in mm]
            mae = np.array([m["mae"] for m in mm])
            lo = mae - np.array([m["mae_ci95"][0] for m in mm]); hi = np.array([m["mae_ci95"][1] for m in mm]) - mae
            ax.barh(range(len(mm)), mae, xerr=[lo, hi], color=[COLOR[n] for n in names], capsize=2, error_kw=dict(lw=.8))
            ax.axvline(mm[0]["mae"], ls="--", c="#888", lw=.8)
            ax.set_yticks(range(len(mm))); ax.set_yticklabels([LABEL[n] for n in names] if j == 0 else [])
            ax.invert_yaxis()
            ax.set_title(f"{B.NAMES[prop]} · 留{'论文' if protocol == 'paper' else '家族'}  (n={mm[0]['n_observations']})", fontsize=10)
            ax.set_xlabel(f"MAE ({mm[0]['unit']})")
    fig.suptitle("碎片特征增量：留组 OOF MAE（误差棒=组 bootstrap 95%，虚线=训练均值）", fontsize=12)
    fig.tight_layout(); fig.savefig(folder / "mae_comparison.svg"); plt.close(fig)


def fig_parity(preds, folder):
    df = pd.DataFrame(preds)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for i, prop in enumerate(["emission_nm", "plqy_pct"]):
        for j, n in enumerate(["ridge_base", "xgb_base", "xgb_desc_fp"]):
            ax = axes[i, j]
            d = df[(df.task == prop) & (df.protocol == "family") & (df.model == n)]
            fams = sorted(d.family_label.unique())
            cmap = plt.get_cmap("tab20")
            for k, f in enumerate(fams):
                s = d[d.family_label == f]
                ax.scatter(s.actual, s.predicted, s=22, color=cmap(k % 20), label=f, alpha=.85, edgecolor="white", lw=.4)
            lim = [min(d.actual.min(), d.predicted.min()), max(d.actual.max(), d.predicted.max())]
            ax.plot(lim, lim, c="#444", lw=.8)
            w = 1 / d.structure_id.map(d.structure_id.value_counts())
            ax.set_title(f"{B.NAMES[prop]} · {LABEL[n]} · 留家族  结构等权 MAE={np.average(np.abs(d.actual - d.predicted), weights=w):.1f}", fontsize=10)
            ax.set_xlabel("实测"); ax.set_ylabel("OOF 预测")
            if j == 2:
                ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout(); fig.savefig(folder / "oof_parity.svg"); plt.close(fig)


def fig_shap(shaps, folder):
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, (prop, rows) in zip(axes, shaps.items()):
        lab = [r["feature"] + (f"  {r['substructure']}" if r["substructure"] else "") for r in rows]
        ax.barh(range(len(rows)), [r["mean_abs_shap"] for r in rows],
                color=["#8c2f39" if r["feature"].startswith(("frag_", "fp_")) else "#6d8fb3" for r in rows])
        ax.set_yticks(range(len(rows))); ax.set_yticklabels(lab, fontsize=8); ax.invert_yaxis()
        ax.set_title(f"{B.NAMES[prop]}：XGB(+描述符+指纹) 全量拟合 mean|SHAP|\n红=碎片特征 蓝=结构/几何基线（描述性，非因果）", fontsize=10)
    fig.tight_layout(); fig.savefig(folder / "shap_top.svg"); plt.close(fig)


def fig_space(lib, tab, frame, folder):
    ok, fps, freq = lib
    keep = (freq >= 0.02) & (freq <= 0.98)
    X = fps[:, keep].astype(bool)
    emb = TSNE(n_components=2, metric="jaccard", init="random", perplexity=40, random_state=SEED).fit_transform(X)
    pos = dict(zip(ok.structure_id, emb))
    cls = tab.loc[ok.structure_id, "cation_class"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2))
    cmap = {"phosphonium": "#8c2f39", "quaternary_ammonium": "#2f5f8f", "protonated_amine": "#6a994e",
            "pyridinium_like": "#e0a458", "amidinium": "#9b5de5", "other": "#999", "none": "#ccc"}
    for c, col in cmap.items():
        s = cls == c
        name = {"none": "无有机阳离子（中性配合物等）", "other": "其他/未定电荷（单键回退）"}.get(c, c)
        axes[0].scatter(emb[s, 0], emb[s, 1], s=4, color=col, alpha=.55, label=f"{name} ({s.sum()})")
    axes[0].legend(markerscale=3, fontsize=8, frameon=False)
    axes[0].set_title(f"全库有机碎片化学空间（t-SNE / Jaccard，{len(ok)} 结构）按阳离子类别", fontsize=10)
    axes[1].scatter(emb[:, 0], emb[:, 1], s=3, color="#ddd")
    for prop, mk in (("emission_nm", "o"),):
        d = frame[frame.property == prop].groupby("structure_id").target.median()
        xy = np.array([pos[s] for s in d.index if s in pos]); v = [d[s] for s in d.index if s in pos]
        sc = axes[1].scatter(xy[:, 0], xy[:, 1], c=v, cmap="turbo", s=46, edgecolor="k", lw=.5, marker=mk)
        fig.colorbar(sc, ax=axes[1], label="发射峰 nm（结构中位数）")
    d = frame[frame.property == "plqy_pct"].groupby("structure_id").target.median()
    xy = np.array([pos[s] for s in d.index if s in pos])
    axes[1].scatter(xy[:, 0], xy[:, 1], s=[12 + 2.2 * d[s] for s in d.index if s in pos], facecolor="none",
                    edgecolor="#333", lw=.8, label="PLQY（圈大小）")
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].set_title("训练集结构在库中的位置：颜色=发射峰，空心圈=PLQY", fontsize=10)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(folder / "cation_space.svg"); fig.savefig(folder / "cation_space.png", dpi=160); plt.close(fig)
    return len([s for s in frame.structure_id.unique() if s in pos])


def html(metrics, shaps, cover, folder):
    best = []
    for prop in B.PROPERTIES:
        for protocol in ["paper", "family"]:
            mm = {m["model"]: m for m in metrics if m["task"] == prop and m["protocol"] == protocol}
            row = "".join(f"<td>{mm[n]['mae']:.3g}<br><small>[{mm[n]['mae_ci95'][0]:.3g}, {mm[n]['mae_ci95'][1]:.3g}]</small></td>" for n in MODELS)
            best.append(f"<tr><th>{B.NAMES[prop]} · 留{'论文' if protocol == 'paper' else '家族'} (n={mm['training_mean']['n_observations']})</th>{row}</tr>")
    head = "".join(f"<th>{LABEL[n]}</th>" for n in MODELS)
    (OUT / "index.html").write_text(f"""<!doctype html><meta charset=utf-8><title>碎片特征 × XGBoost</title>
<style>body{{font-family:-apple-system,'PingFang SC',sans-serif;max-width:1600px;margin:24px auto;background:#fffdf8;color:#222}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ddd;padding:4px 8px;text-align:center}}img{{width:100%;margin:12px 0}}small{{color:#888}}</style>
<h1>有机碎片特征 × XGBoost：增量评估</h1>
<p>与 canonical 基线同一观察集、同一留论文/留家族传递分组、按结构等权、固定超参（未调参）。MAE 下为组 bootstrap 95% 区间（不含重新拟合不确定性）。
训练结构中 {cover} 个有成功解析的碎片；内部交叉验证，无外部独立验证。</p>
<table><tr><th></th>{head}</tr>{''.join(best)}</table>
<img src="figures/mae_comparison.svg"><img src="figures/oof_parity.svg"><img src="figures/shap_top.svg"><img src="figures/cation_space.png">""")


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "figures").mkdir(exist_ok=True)
    frame, num, cats = B.prepare()
    frame["structure_id"] = frame.structure_id.astype(str)
    tab, fpcols, fpinfo, lib = fragment_table()
    desc = [c for c in tab.columns if c.startswith("frag_")]
    miss = sorted(set(frame.structure_id) - set(tab.index))
    print("no CIF → fragment features missing (NaN):", miss, flush=True)
    frame = frame.join(tab[desc + fpcols + ["cation_class"]], on="structure_id")
    frame["cation_class"] = frame.cation_class.fillna("no_cif")
    fsets = feature_lists(num, cats, desc, fpcols)
    metrics, preds, shaps = [], [], {}
    for prop in B.PROPERTIES:
        sub = frame[frame.property == prop].reset_index(drop=True)
        m, p = evaluate(sub, prop, fsets); metrics += m; preds += p
        if prop in ("emission_nm", "plqy_pct"):
            shaps[prop] = shap_top(sub, fsets, fpinfo)
    pd.DataFrame(metrics).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(preds).to_csv(OUT / "oof_predictions.csv", index=False)
    pd.DataFrame([dict(task=k, **r) for k, v in shaps.items() for r in v]).to_csv(OUT / "shap_top.csv", index=False)
    style(); folder = OUT / "figures"
    fig_mae(metrics, folder); fig_parity(preds, folder); fig_shap(shaps, folder)
    cover = fig_space(lib, tab, frame, folder)
    html(metrics, shaps, cover, folder)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        inputs={str(p.relative_to(ROOT)): B.sha(p) for p in [B.TARGETS, FRAG, Path(__file__)]},
        seed=SEED, xgb=XGB, models={k: list(v) for k, v in MODELS.items()}, n_desc=len(desc), n_fp_bits=len(fpcols),
        fp_filter="Morgan r2 1024 bits; keep bits with 2%-98% presence over all status==ok library structures (target-free)",
        protocol="Identical to train_canonical_baseline.py: LOGO paper/family transitive groups, structure-balanced weights, no tuning.",
        structures_without_cif=miss, cation_class_counts_train=Counter(frame.drop_duplicates("structure_id").cation_class)), ensure_ascii=False, indent=1, default=str))
    print("→", OUT)


if __name__ == "__main__":
    main()
