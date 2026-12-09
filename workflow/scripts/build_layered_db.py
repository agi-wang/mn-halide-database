#!/usr/bin/env python3
"""Build the layered canonical database under 03_curated/layered/.

Hierarchy (paper-rooted):
  L0 papers.csv              one row per PDF (paper_id = PDF filename)
  L1 paper_parse.csv         text-layer / extraction coverage per paper
  L2 paper_facts.csv         paper-level facts (ccdc/sg/formula/doi ...)
  L3 paper_structures.csv    paper <-> structure bridge
  L4 structure_details.csv   per-structure crystallographic detail
  L5 compounds.csv           compound registry (copy of collected table)
  L6 conditions.csv          measurement conditions (copy)
  L7 observations.csv        unified measurement layer (v1 curated + v2 + v3)
  L8 curated_observations.csv reviewed/training-ready observations (copy)

Read-only w.r.t. all upstream artifacts; writes only into 03_curated/layered/.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd

from formula_parse import parse_formula, key as formula_key

ROOT = Path(__file__).resolve().parent.parent
RAW_PDF = ROOT / "00_raw" / "literature"
TXT_DIR = ROOT / "02_extracted" / "pdf_text"
STRUCT_DIR = ROOT / "01_structures"
EXT = ROOT / "02_extracted"
COL = ROOT / "03_curated" / "collected"
OUT = ROOT / "03_curated" / "layered"


def doi_norm(s):
    if pd.isna(s):
        return ""
    s = str(s).strip().lower()
    s = re.sub(r"^https?://(dx\.)?doi\.org/", "", s)
    return s.rstrip(".")


def paper_id_of(path_or_pdf):
    """Normalize any source reference to paper_id = '<stem>.pdf'."""
    if pd.isna(path_or_pdf):
        return ""
    s = str(path_or_pdf).strip()
    s = s.replace("\\", "/")
    base = s.rsplit("/", 1)[-1]
    if base.lower().endswith(".txt"):
        base = base[:-4] + ".pdf"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---------- load upstream ----------
    master = pd.read_csv(EXT / "mnbr_pdf_master.csv", dtype=str)
    master["paper_id"] = master["pdf"].map(paper_id_of)
    master["doi_n"] = master["doi"].map(doi_norm)

    facts = pd.read_csv(EXT / "paper_facts_v3.csv", dtype=str)
    facts["paper_id"] = facts["pdf"].map(paper_id_of)

    meas = pd.read_csv(COL / "measurements.csv", dtype=str, low_memory=False)
    meas["paper_id"] = meas["source_file"].map(paper_id_of)
    meas.loc[meas["paper_id"] == "", "paper_id"] = (
        meas.loc[meas["paper_id"] == "", "sp_source_text_path"].map(paper_id_of))
    meas["doi_n"] = meas["sp_source_doi"].map(doi_norm)

    expanded = pd.read_csv(COL / "reviewed_structure_properties_expanded.csv",
                           dtype=str, low_memory=False)
    expanded["paper_id"] = expanded["sp_source_text_path"].map(paper_id_of)
    expanded.loc[expanded["paper_id"] == "", "paper_id"] = (
        expanded.loc[expanded["paper_id"] == "", "source_file"].map(paper_id_of))

    v2 = pd.read_csv(EXT / "values_long_v2.csv", dtype=str, low_memory=False)
    v2["paper_id"] = v2["pdf"].map(paper_id_of)
    v3 = pd.read_csv(EXT / "values_long_v3_extra.csv", dtype=str, low_memory=False)
    v3["paper_id"] = v3["pdf"].map(paper_id_of)

    structures = pd.read_csv(COL / "structures.csv", dtype=str, low_memory=False)
    compounds = pd.read_csv(COL / "compounds.csv", dtype=str)
    conditions = pd.read_csv(COL / "conditions.csv", dtype=str, low_memory=False)
    cifp = pd.read_csv(STRUCT_DIR / "cif_parameters.csv", dtype=str, low_memory=False)
    geom = pd.read_csv(STRUCT_DIR / "mn_site_geometry.csv", dtype=str, low_memory=False)
    mn_sites = pd.read_csv(STRUCT_DIR / "mn_sites.csv", dtype=str, low_memory=False)

    spm_path = STRUCT_DIR / "structure_paper_map.json"
    spm = json.loads(spm_path.read_text()) if spm_path.exists() else {}

    # ---------- L0 papers ----------
    pdf_files = {p.name for p in RAW_PDF.glob("*.pdf")}
    txt_files = {p.name[:-4] + ".pdf" for p in TXT_DIR.glob("*.txt")}
    all_papers = sorted(pdf_files | txt_files |
                        set(master["paper_id"]) | set(facts["paper_id"]) |
                        set(v2["paper_id"]) | set(v3["paper_id"]) |
                        set(meas["paper_id"]) | set(expanded["paper_id"]))

    # doi resolution: master > facts > measurements > expanded
    doi_map = {}
    for df, col in ((master, "doi_n"),):
        for pid, d in zip(df["paper_id"], df[col]):
            if d and pid not in doi_map:
                doi_map[pid] = d
    for df in (facts, meas, expanded):
        dcol = "doi_n" if "doi_n" in df.columns else None
        for pid, d in zip(df["paper_id"], df[dcol] if dcol else [""] * len(df)):
            if d and pid not in doi_map:
                doi_map[pid] = d
    # fact_type=doi rows in facts
    for pid, val in zip(facts.loc[facts["fact_type"] == "doi", "paper_id"],
                        facts.loc[facts["fact_type"] == "doi", "fact_value"]):
        d = doi_norm(val)
        if d and pid not in doi_map:
            doi_map[pid] = d

    papers = pd.DataFrame({"paper_id": all_papers})
    papers["doi"] = papers["paper_id"].map(doi_map).fillna("")
    papers["pdf_path"] = papers["paper_id"].map(
        lambda p: f"00_raw/literature/{p}" if p in pdf_files else "")
    papers["txt_path"] = papers["paper_id"].map(
        lambda p: f"02_extracted/pdf_text/{p[:-4]}.txt"
        if p in txt_files else "")
    papers["pdf_exists"] = papers["paper_id"].isin(pdf_files).astype(int)
    papers["txt_exists"] = papers["paper_id"].isin(txt_files).astype(int)
    papers["in_pdf_master"] = papers["paper_id"].isin(set(master["paper_id"])).astype(int)
    papers["doi_group_size"] = papers["doi"].map(
        papers.loc[papers["doi"] != "", "doi"].value_counts()).fillna(0).astype(int)

    # fetch-queue enrichment (download priority / OA status per DOI)
    queue_path = ROOT / "05_deliverables" / "paper_fetch_queue.csv"
    if queue_path.exists():
        queue = pd.read_csv(queue_path, dtype=str)
        queue["doi_n"] = queue["doi"].map(doi_norm)
        qmap = queue.drop_duplicates("doi_n").set_index("doi_n")
        for col, name in [("priority", "fetch_priority"), ("journal", "fetch_journal"),
                          ("n_cifs", "fetch_n_cifs"), ("has_ClI", "fetch_has_ClI"),
                          ("title_lum", "fetch_title_lum"), ("oa_attempt", "fetch_oa_attempt"),
                          ("title", "fetch_title")]:
            if col in qmap.columns:
                papers[name] = papers["doi"].map(qmap[col]).fillna("")
    # material-family dimension: current corpus is the Mn-halide family;
    # future families (perovskite PV, phosphors, ...) get tagged on ingest
    papers["family"] = "mn_halide"

    # file-level dedup: losers were moved to _dup_quarantine dirs; keep rows
    # for provenance, flag role so consumers can filter to dedup_role='keep'
    dedup_path = EXT / "pdf_dedup_map.csv"
    if dedup_path.exists():
        dedup = pd.read_csv(dedup_path, dtype=str).drop_duplicates("paper_id")
        papers = papers.merge(dedup, on="paper_id", how="left")
    else:
        papers["dup_cluster_id"] = papers["dedup_role"] = papers["dup_keep_paper_id"] = ""
    papers["dup_cluster_id"] = papers["dup_cluster_id"].fillna("")
    papers["dedup_role"] = papers["dedup_role"].fillna("unique")
    papers["dup_keep_paper_id"] = papers["dup_keep_paper_id"].fillna("")
    papers = papers.sort_values("paper_id").reset_index(drop=True)
    papers.to_csv(OUT / "papers.csv", index=False)

    # ---------- L1 paper_parse ----------
    parse = papers[["paper_id", "txt_path", "txt_exists"]].copy()
    txt_chars = {}
    for pid in parse.loc[parse["txt_exists"] == 1, "paper_id"]:
        fp = TXT_DIR / f"{pid[:-4]}.txt"
        try:
            txt_chars[pid] = fp.stat().st_size
        except OSError:
            txt_chars[pid] = 0
    parse["txt_bytes"] = parse["paper_id"].map(txt_chars).fillna(0).astype(int)
    for name, df in (("n_obs_v1", meas), ("n_obs_v2", v2), ("n_obs_v3", v3)):
        parse[name] = parse["paper_id"].map(df["paper_id"].value_counts()).fillna(0).astype(int)
    parse["n_facts_v3"] = parse["paper_id"].map(
        facts["paper_id"].value_counts()).fillna(0).astype(int)
    parse["parse_status"] = parse["txt_exists"].map(
        {1: "text_extracted", 0: "no_text_layer"})
    parse = parse.sort_values("paper_id").reset_index(drop=True)
    parse.to_csv(OUT / "paper_parse.csv", index=False)

    # ---------- L2 paper_facts ----------
    pf = facts[["paper_id", "fact_type", "fact_value", "page", "context"]].copy()
    pf["fact_source"] = "v3"
    # IMA-mined per-paper facts (mn_all_facts_long) as a second source
    ima_path = EXT / "mn_all_facts_long.csv"
    if ima_path.exists():
        ima = pd.read_csv(ima_path, dtype=str, low_memory=False)
        if {"pdf", "field", "value"}.issubset(ima.columns):
            ima = ima.rename(columns={"field": "fact_type", "value": "fact_value"})
            ima["paper_id"] = ima["pdf"].map(paper_id_of)
            ima = ima.reindex(columns=["paper_id", "fact_type", "fact_value", "context"])
            ima["page"] = ""
            ima["fact_source"] = "ima_mined"
            pf = pd.concat([pf, ima], ignore_index=True)
    pf = pf.sort_values(["paper_id", "fact_source", "fact_type"]).reset_index(drop=True)
    pf.to_csv(OUT / "paper_facts.csv", index=False)

    # ---------- L2b paper_reported (mnbr_pdf_master wide table) ----------
    rep = master.drop(columns=["pdf", "doi_n", "paper_id"], errors="ignore").copy()
    rep.insert(0, "paper_id", master["paper_id"])
    rep = rep.sort_values("paper_id").reset_index(drop=True)
    rep.to_csv(OUT / "paper_reported.csv", index=False)

    # ---------- L3 paper_structures ----------
    bridge_rows = []
    seen = set()

    def add_bridge(pid, sid, cid, formula, sg, src, conf):
        if not pid or not sid or sid == "nan":
            return
        key = (pid, str(sid))
        if key in seen:
            return
        seen.add(key)
        bridge_rows.append(dict(paper_id=pid, structure_id=sid, compound_id=cid or "",
                                link_source=src, link_confidence=conf))

    st_lookup = structures.set_index("structure_id")
    for df in (meas, expanded):
        sub = df[df["structure_id"].notna() & (df["structure_id"] != "")
                 & (df["structure_id"] != "nan")]
        for pid, sid, cid in zip(sub["paper_id"], sub["structure_id"],
                                 sub["compound_id"]):
            sid_s = str(int(float(sid))) if re.fullmatch(r"\d+\.0?", str(sid)) else str(sid)
            add_bridge(pid, sid_s, cid, "", "", "measurement", "high")

    for sid, txt in spm.items():
        add_bridge(paper_id_of(txt), str(sid), "", "", "", "structure_paper_map", "medium")

    # doi fallback: structures.doi -> papers sharing that doi
    doi_to_papers = papers.loc[papers["doi"] != "", ["paper_id", "doi"]]
    doi_groups = doi_to_papers.groupby("doi")["paper_id"].apply(list).to_dict()
    for _, row in structures.iterrows():
        d = doi_norm(row.get("doi"))
        sid = row.get("structure_id")
        if not d or pd.isna(sid) or not str(sid).strip():
            continue
        for pid in doi_groups.get(d, []):
            add_bridge(pid, str(int(float(sid))) if re.fullmatch(r"\d+\.0?", str(sid)) else str(sid),
                       row.get("compound_id", ""), "", "", "doi_fallback", "low")

    # ---------- readthrough adjudications (v2 + v3 batch_run outputs) ----------
    adj_rows, pc_rows = [], []
    formula2cid = {}
    pkey2cid = {}
    for _, cr in compounds.iterrows():
        fkey = re.sub(r"[^A-Za-z0-9]", "", str(cr.get("formula", ""))).upper()
        if fkey:
            formula2cid.setdefault(fkey, cr.get("compound_id", ""))
        comp = parse_formula(cr.get("formula", ""))
        if comp:
            pkey2cid.setdefault(formula_key(comp), cr.get("compound_id", ""))

    def cid_for_formula(fstr):
        """formula string -> compound_id: parsed-element match, then raw fkey."""
        comp = parse_formula(fstr)
        if comp:
            cid = pkey2cid.get(formula_key(comp), "")
            if cid:
                return cid
        fkey = re.sub(r"[^A-Za-z0-9]", "", str(fstr)).upper()
        return formula2cid.get(fkey, "")

    for ver, rt_dir in (("v2", COL / "pilot_readthrough_v2"),
                        ("v3", COL / "pilot_readthrough_v3")):
        man_path = rt_dir / "packages" / "manifest.csv"
        pkg2paper = {}
        if man_path.exists():
            man = pd.read_csv(man_path, dtype=str, keep_default_na=False)
            for pkg, sid in zip(man["pkg_id"], man["sample_id"]):
                pkg2paper[pkg] = paper_id_of(f"{sid}.pdf") if sid else ""
        br_dir = rt_dir / "batch_run"
        if not br_dir.exists():
            continue
        for f in sorted(br_dir.glob("*_assignments.csv")):
            m = re.match(r"(P\d+)_", f.name)
            if not m:
                continue
            pkg = m.group(1)
            pid = pkg2paper.get(pkg, "")
            try:
                adf = pd.read_csv(f, dtype=str, keep_default_na=False)
            except Exception:
                continue
            for _, r in adf.iterrows():
                mid = r.get("measurement_id", "")
                adj_rows.append(dict(
                    obs_key=f"{ver}:{mid}", layer=f"{ver}_raw",
                    paper_id=pid, pkg_id=pkg,
                    status=r.get("status", ""),
                    paper_compound=r.get("paper_compound", ""),
                    compound_formula=r.get("compound_formula", ""),
                    confidence=r.get("confidence", ""),
                    evidence_quote=r.get("evidence_quote", ""),
                    notes=r.get("notes", "")))
        for f in sorted(br_dir.glob("*_compounds.csv")):
            m = re.match(r"(P\d+)_", f.name)
            if not m:
                continue
            pkg = m.group(1)
            pid = pkg2paper.get(pkg, "")
            try:
                cdf = pd.read_csv(f, dtype=str, keep_default_na=False)
            except Exception:
                continue
            for _, r in cdf.iterrows():
                pc_rows.append(dict(
                    paper_id=pid, pkg_id=pkg,
                    paper_compound=r.get("compound_label", ""),
                    formula=r.get("formula", ""),
                    ccdc_id=r.get("ccdc_id", ""),
                    in_library_structure_ids=r.get("in_library_structure_ids", ""),
                    notes=r.get("notes", "")))
                # upgrade bridge with adjudicated structure links
                for sid in re.split(r"[;,\s]+", str(r.get("in_library_structure_ids", ""))):
                    sid = sid.strip()
                    if sid and sid != "nan":
                        add_bridge(pid, sid, "", "", "",
                                   "readthrough_compound", "high")

    adj = pd.DataFrame(adj_rows)
    if len(adj):
        adj = adj.sort_values(["paper_id", "obs_key"]).reset_index(drop=True)
    adj.to_csv(OUT / "adjudications.csv", index=False)
    pcdf = pd.DataFrame(pc_rows)
    if len(pcdf):
        pcdf = pcdf.sort_values(["paper_id", "paper_compound"]).reset_index(drop=True)
    pcdf.to_csv(OUT / "paper_compounds.csv", index=False)

    # compound_id resolution for adjudicated formulas (best-effort)
    if len(adj):
        adj["compound_id"] = adj["compound_formula"].map(cid_for_formula)
        adj.to_csv(OUT / "adjudications.csv", index=False)

    bridge = pd.DataFrame(bridge_rows)
    if len(bridge):
        bridge = bridge.merge(
            structures[["structure_id", "compound_id", "formula", "space_group",
                        "crystal_system", "ccdc_id", "cod_id", "cif_path",
                        "phase", "structure_temperature", "review_status"]]
            .rename(columns={"compound_id": "compound_id_st"}),
            left_on="structure_id", right_on="structure_id", how="left")
        # prefer bridge compound_id, fill missing from structures
        bridge["compound_id"] = bridge["compound_id"].replace("", pd.NA).fillna(
            bridge["compound_id_st"]).fillna("")
        bridge = bridge.drop(columns=["compound_id_st"])
    bridge = bridge.sort_values(["paper_id", "structure_id"]).reset_index(drop=True)
    bridge.to_csv(OUT / "paper_structures.csv", index=False)

    # ---------- L4 structure_details ----------
    det = structures.copy()
    det["structure_id"] = det["structure_id"].map(
        lambda s: str(int(float(s))) if re.fullmatch(r"\d+\.?0*", str(s)) else str(s))

    # cell parameters parsed directly from each CIF (covers all 4,942,
    # unlike cif_parameters.csv which only holds the 39-row IUCrData subset)
    CELL_KEYS = {
        "cell_a": r"_cell_length_a\s+([-\d.]+)",
        "cell_b": r"_cell_length_b\s+([-\d.]+)",
        "cell_c": r"_cell_length_c\s+([-\d.]+)",
        "cell_alpha": r"_cell_angle_alpha\s+([-\d.]+)",
        "cell_beta": r"_cell_angle_beta\s+([-\d.]+)",
        "cell_gamma": r"_cell_angle_gamma\s+([-\d.]+)",
        "cell_volume": r"_cell_volume\s+([-\d.]+)",
        "cell_Z": r"_cell_formula_units_Z\s+([-\d.]+)",
        "cell_density": r"_exptl_crystal_density_(?:diffrn|meas)\s+([-\d.]+)",
        "cell_formula_sum": r"_chemical_formula_sum\s+'?([^'\n]+)'?",
        "cell_sg_hm": r"_space_group_name_H-M_alt\s+'?([^'\n]+)'?",
    }

    def parse_cif(fp):
        try:
            txt = Path(fp).read_text(errors="replace")[:200_000]
        except OSError:
            return {}
        out = {}
        for k, pat in CELL_KEYS.items():
            m = re.search(pat, txt)
            if m:
                out[k] = m.group(1).strip()
        return out

    cif_rows = []
    for _, r in det.iterrows():
        fp = r.get("cif_path", "")
        if fp and Path(fp).exists():
            cif_rows.append({"structure_id": r["structure_id"], **parse_cif(fp)})
    cif_df = pd.DataFrame(cif_rows)
    if len(cif_df):
        det = det.merge(cif_df, on="structure_id", how="left")
    cp = cifp.copy()
    cp["cod_id"] = cp["cod_id"].map(
        lambda s: str(int(float(s))) if re.fullmatch(r"\d+\.0?", str(s)) else str(s))
    det["cod_id_k"] = det["cod_id"].map(
        lambda s: str(int(float(s))) if re.fullmatch(r"\d+\.0?", str(s)) else str(s))
    keep_cp = ["cod_id", "formula_sum", "name_mineral", "space_group", "a", "b", "c",
               "alpha", "beta", "gamma", "volume", "Z", "R1", "wR",
               "journal", "year", "title"]
    det = det.merge(cp[keep_cp].add_prefix("cif_"),
                    left_on="cod_id_k", right_on="cif_cod_id", how="left").drop(
        columns=["cod_id_k", "cif_cod_id"])
    det = det.merge(geom.add_prefix("g_"), left_on="structure_id",
                    right_on="g_structure_id", how="left").drop(columns=["g_structure_id"])
    # ligand-field / Mn-Mn descriptors (03_features/cif_descriptors.csv)
    desc_path = ROOT / "03_features" / "cif_descriptors.csv"
    if desc_path.exists():
        desc = pd.read_csv(desc_path, dtype=str, low_memory=False)
        desc = desc.rename(columns={c: f"d_{c}" for c in desc.columns})
        desc["d_cod_id_k"] = desc["d_cod_id"].map(
            lambda s: str(int(float(s))) if re.fullmatch(r"\d+\.?0*", str(s)) else str(s))
        det["_cif_id"] = det["cif_path"].map(
            lambda p: Path(str(p)).stem if str(p) else "")
        keep_desc = [c for c in desc.columns if c != "d_cod_id"]
        det = det.merge(desc[keep_desc],
                        left_on="_cif_id", right_on="d_cod_id_k", how="left"
                        ).drop(columns=["d_cod_id_k", "_cif_id"], errors="ignore")
    # aggregate mn_sites -> bond-length stats per structure
    if len(mn_sites):
        ms = mn_sites.copy()
        for c in ("mean_bond_A", "min_bond_A", "max_bond_A", "mean_angle_deg"):
            ms[c] = pd.to_numeric(ms[c], errors="coerce")
        bl = ms["bond_lengths_A"].fillna("")
        ms["_n_bonds"] = bl.map(lambda s: s.count(";") + 1 if s.strip() else 0)
        agg = ms.groupby("structure_id").agg(
            mn_n_sites=("site_label", "count"),
            mn_mean_bond_all_A=("mean_bond_A", "mean"),
            mn_min_bond_A=("min_bond_A", "min"),
            mn_max_bond_A=("max_bond_A", "max"),
            mn_mean_angle_deg=("mean_angle_deg", "mean"),
        ).reset_index()
        det = det.merge(agg, on="structure_id", how="left")
    # series membership count per structure
    series_path = COL / "series.csv"
    if series_path.exists():
        series = pd.read_csv(series_path, dtype=str, low_memory=False)
        series.to_csv(OUT / "series.csv", index=False)
        sn = series["structure_id"].value_counts().rename("n_series_members")
        det["structure_id_s"] = det["structure_id"].astype(str)
        det = det.merge(sn.rename_axis("structure_id_s").reset_index(),
                        on="structure_id_s", how="left").drop(columns=["structure_id_s"])
        det["n_series_members"] = det["n_series_members"].fillna(0).astype(int)
    det = det.sort_values("structure_id").reset_index(drop=True)
    det.to_csv(OUT / "structure_details.csv", index=False)

    # halide_scope per paper: halides of structures linked via the bridge
    hs = det[["structure_id", "halide_nominal"]].copy()
    hs["structure_id"] = hs["structure_id"].astype(str)
    hs = hs[hs["halide_nominal"] != ""]
    b = bridge[["paper_id", "structure_id"]].copy()
    b["structure_id"] = b["structure_id"].astype(str)
    pm = b.merge(hs, on="structure_id", how="inner")

    def _hal_scope(g):
        vals = sorted(set(g["halide_nominal"]))
        if not vals:
            return ""
        return vals[0] if len(vals) == 1 else "mixed"

    scope_map = pm.groupby("paper_id").apply(_hal_scope)
    papers["halide_scope"] = papers["paper_id"].map(scope_map).fillna("")
    papers.to_csv(OUT / "papers.csv", index=False)

    # ---------- L5/L6 copies ----------
    compounds.to_csv(OUT / "compounds.csv", index=False)
    conditions.to_csv(OUT / "conditions.csv", index=False)

    # characterization seed catalog (small)
    char_path = EXT / "characterization.csv"
    if char_path.exists():
        pd.read_csv(char_path, dtype=str).to_csv(OUT / "characterization_catalog.csv", index=False)

    # ---------- L7 observations (unified) ----------
    CORE = ["obs_key", "layer", "legacy_id", "paper_id", "doi", "compound_id",
            "structure_id", "condition_id", "property", "value_raw", "unit_raw",
            "value_normalized", "unit_normalized", "method", "excitation_nm",
            "monitoring_nm", "emission_assignment", "page", "table_figure",
            "temperature_K", "temperature_C", "temperature_text", "temp_variable",
            "sample_state", "atmosphere", "solvent", "concentration",
            "lifetime_component", "phase_hint", "lambda_ex_nm",
            "evidence_quote", "evidence_context", "value_status", "review_status",
            "target_eligible", "link_status", "extra_json"]

    obs_frames = []

    # v1 curated measurements
    v1map = meas.set_index("measurement_id")
    def _s(x):
        return "" if pd.isna(x) else str(x)

    for mid, r in v1map.iterrows():
        quote = _s(r.get("sp_evidence_quote")) or _s(r.get("rt_evidence_quote"))
        ctx = _s(r.get("sp_evidence_context"))
        extra = {k: r.get(k, "") for k in
                 ["value_si", "unit_si", "value_pct", "qc_flags", "dup_group",
                  "dedup_role", "n_repeats", "emission_channel",
                  "lifetime_regime", "condition_scope", "observation_version",
                  "sp_candidate_structure_ids", "sp_target_exclusion",
                  "sp_material_id", "source_measurement_ids_json"]}
        obs_frames.append(dict(
            obs_key=f"v1:{mid}", layer="v1_curated", legacy_id=mid,
            paper_id=r.get("paper_id", ""), doi=doi_norm(r.get("doi")),
            compound_id=r.get("compound_id", ""),
            structure_id=(str(int(float(r["structure_id"])))
                          if pd.notna(r.get("structure_id")) and str(r.get("structure_id")) not in ("", "nan")
                          and re.fullmatch(r"\d+\.?0*", str(r.get("structure_id")))
                          else ("" if pd.isna(r.get("structure_id")) else str(r.get("structure_id")))),
            condition_id=r.get("condition_id", ""), property=r.get("property", ""),
            value_raw=r.get("value_raw", ""), unit_raw=r.get("unit_raw", ""),
            value_normalized=r.get("value_normalized", ""),
            unit_normalized=r.get("unit_normalized", ""),
            method=r.get("method", ""), excitation_nm=r.get("excitation_nm", ""),
            monitoring_nm=r.get("monitoring_nm", ""),
            emission_assignment=r.get("emission_assignment", ""),
            page=r.get("page", ""), table_figure=r.get("page_table_figure", ""),
            temperature_K="", temperature_C="",
            temperature_text=r.get("temperature_text", ""),
            temp_variable=r.get("temp_variable", ""),
            sample_state=r.get("sample_state", ""),
            atmosphere=r.get("atmosphere", ""), solvent=r.get("solvent", ""),
            concentration=r.get("concentration", ""),
            lifetime_component=r.get("lifetime_component", ""),
            phase_hint="", lambda_ex_nm="",
            evidence_quote=quote, evidence_context=ctx,
            value_status=r.get("value_status", ""),
            review_status=";".join(x for x in [r.get("rt_status", ""),
                                                r.get("sp_review_status", "")] if pd.notna(x) and x),
            target_eligible=r.get("sp_target_eligible", ""),
            link_status=r.get("link_status", ""),
            extra_json=json.dumps({k: ("" if pd.isna(v) else v) for k, v in extra.items()},
                                  ensure_ascii=False)))

    # v2 raw extraction
    v1_status = {m: _s(r.get("value_status")) + "|" + _s(r.get("sp_review_status"))
                 for m, r in v1map.iterrows()}
    for _, r in v2.iterrows():
        hint = {}
        try:
            hint = json.loads(r.get("v1_hint") or "{}")
        except Exception:
            pass
        hmid = hint.get("measurement_id", "")
        obs_frames.append(dict(
            obs_key=f"v2:{r['v2_id']}", layer="v2_raw", legacy_id=r["v2_id"],
            paper_id=r["paper_id"], doi="",
            compound_id="", structure_id="", condition_id="",
            property=r["property"], value_raw=r["value_raw"],
            unit_raw=r["unit_raw"], value_normalized=r["value_normalized"],
            unit_normalized=r["unit_normalized"], method="",
            excitation_nm="", monitoring_nm="",
            emission_assignment=r.get("emission_assignment", "") or "",
            page=r["page"], table_figure=r.get("table_figure", ""),
            temperature_K=r.get("temperature_K", ""),
            temperature_C=r.get("temperature_C", ""),
            temperature_text="", temp_variable="",
            sample_state="", atmosphere="", solvent="", concentration="",
            lifetime_component="", phase_hint="",
            lambda_ex_nm="",
            evidence_quote="", evidence_context=r.get("context", ""),
            value_status="", review_status="pending_readthrough",
            target_eligible="", link_status="",
            extra_json=json.dumps(
                {"pos": r.get("pos", ""), "v2_flag": r.get("v2_flag", ""),
                 "v1_hint": hint,
                 "v1_review": v1_status.get(hmid, "")}, ensure_ascii=False)))

    # v3 raw extraction
    for _, r in v3.iterrows():
        obs_frames.append(dict(
            obs_key=f"v3:{r['v3_id']}", layer="v3_raw", legacy_id=r["v3_id"],
            paper_id=r["paper_id"], doi="",
            compound_id="", structure_id="", condition_id="",
            property=r["property"], value_raw=r["value_raw"],
            unit_raw=r["unit_raw"], value_normalized=r["value_normalized"],
            unit_normalized=r["unit_normalized"], method="",
            excitation_nm="", monitoring_nm="",
            emission_assignment=r.get("emission_assignment", "") or "",
            page=r["page"], table_figure=r.get("table_figure", ""),
            temperature_K=r.get("temperature_K", ""),
            temperature_C=r.get("temperature_C", ""),
            temperature_text="", temp_variable="",
            sample_state="", atmosphere="", solvent="", concentration="",
            lifetime_component="", phase_hint=r.get("phase_hint", ""),
            lambda_ex_nm=r.get("lambda_ex_nm", ""),
            evidence_quote="", evidence_context=r.get("context", ""),
            value_status="", review_status="pending_readthrough",
            target_eligible="", link_status="",
            extra_json=json.dumps(
                {"pos": r.get("pos", ""), "v2_flag": r.get("v2_flag", "")},
                ensure_ascii=False)))

    obs = pd.DataFrame(obs_frames)
    obs = obs.sort_values(["paper_id", "layer", "legacy_id"]).reset_index(drop=True)
    # attach readthrough adjudications (v2/v3) as adj_* columns
    if len(adj):
        adj_map = adj.set_index("obs_key")
        obs["adj_status"] = obs["obs_key"].map(adj_map["status"]).fillna("")
        obs["adj_paper_compound"] = obs["obs_key"].map(adj_map["paper_compound"]).fillna("")
        obs["adj_compound_formula"] = obs["obs_key"].map(adj_map["compound_formula"]).fillna("")
        obs["adj_compound_id"] = obs["obs_key"].map(adj_map["compound_id"]).fillna("")
        obs["adj_confidence"] = obs["obs_key"].map(adj_map["confidence"]).fillna("")
        obs["adj_evidence_quote"] = obs["obs_key"].map(adj_map["evidence_quote"]).fillna("")
    else:
        for c in ["adj_status", "adj_paper_compound", "adj_compound_formula",
                  "adj_compound_id", "adj_confidence", "adj_evidence_quote"]:
            obs[c] = ""
    obs.to_csv(OUT / "observations.csv", index=False)

    # ---------- L8 curated observations ----------
    expanded.to_csv(OUT / "curated_observations.csv", index=False)

    # ---------- L9 synthesis procedures ----------
    synth_path = ROOT / "02_extracted" / "synthesis_procedures.csv"
    if synth_path.exists():
        synth = pd.read_csv(synth_path, dtype=str).fillna("")
        synth["paper_id"] = synth["paper_id"].str.replace(r"\.pdf$", "", regex=True) + ".pdf"
        n_orph = int((~synth["paper_id"].isin(set(papers["paper_id"]))).sum())

        # stable content key: survives synth_id renumbering on re-extraction
        def _synth_key(r):
            txt = re.sub(r"\s+", " ", str(r.get("procedure_text", ""))).strip().lower()
            return hashlib.sha1(
                f"{r['paper_id']}|{r.get('section_pos','')}|{r.get('step_index','')}|{txt}".encode()
            ).hexdigest()[:12]
        synth["synth_key"] = synth.apply(_synth_key, axis=1)

        # compound attribution: unique-compound paper, else label->paper_compounds->formula,
        # else element-formula formula_hint -> compounds registry
        fkey = lambda s: re.sub(r"[^A-Za-z0-9]", "", str(s)).upper()
        lnorm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())

        comp_by_paper = {}
        for pid, g in bridge[bridge["compound_id"].fillna("").astype(str).str.strip() != ""].groupby("paper_id"):
            comp_by_paper[pid] = sorted(set(g["compound_id"]))
        # augment with conditions-layer compound attribution (curated
        # measurement conditions carry compound_id + source pdf)
        if len(conditions) and "compound_id" in conditions.columns:
            csub = conditions[conditions["compound_id"].fillna("").astype(str).str.strip() != ""].copy()
            if len(csub):
                csub["_pid"] = csub["pdf"].astype(str).str.extract(r"([^/]+\.pdf)$")[0]
                for pid, g in csub.groupby("_pid"):
                    cids = sorted(set(g["compound_id"]))
                    merged = sorted(set(comp_by_paper.get(pid, [])) | set(cids))
                    comp_by_paper[pid] = merged
        # augment with adjudication compound_ids (readthrough-assigned)
        if len(adj) and "compound_id" in adj.columns:
            asub = adj[adj["compound_id"].fillna("").astype(str).str.strip() != ""]
            for pid, g in asub.groupby("paper_id"):
                comp_by_paper[pid] = sorted(
                    set(comp_by_paper.get(pid, [])) | set(g["compound_id"]))
        pc2cid = {}
        if len(pcdf):
            for _, r in pcdf.iterrows():
                key, cid = lnorm(r.get("paper_compound", "")), cid_for_formula(r.get("formula", ""))
                if key and cid:
                    pc2cid.setdefault((r["paper_id"], key), cid)
        synth["compound_id"] = ""
        synth["compound_link"] = ""
        for i, r in synth.iterrows():
            pid, cids = r["paper_id"], comp_by_paper.get(r["paper_id"], [])
            cid, link = "", ""
            if len(cids) == 1:
                cid, link = cids[0], "paper_unique"
            else:
                cid = pc2cid.get((pid, lnorm(r.get("compound_label", ""))), "")
                if cid:
                    link = "paper_compound_label"
                else:
                    cid = cid_for_formula(r.get("formula_hint", ""))
                    if cid:
                        link = "formula_hint"
            synth.iat[i, synth.columns.get_loc("compound_id")] = cid
            synth.iat[i, synth.columns.get_loc("compound_link")] = link
        synth.to_csv(OUT / "synthesis_procedures.csv", index=False)
    else:
        synth = pd.DataFrame()
        n_orph = 0

    # ---------- L14/L15 synthesis steps + reagents ----------
    synth_steps = synth_reag = pd.DataFrame()
    for name, fname in (("synth_steps", "synthesis_steps.csv"),
                        ("synth_reag", "synthesis_reagents.csv")):
        p = ROOT / "02_extracted" / fname
        df = pd.read_csv(p, dtype=str).fillna("") if p.exists() else pd.DataFrame()
        df["paper_id"] = df["paper_id"].str.replace(r"\.pdf$", "", regex=True) + ".pdf" if len(df) else df
        if name == "synth_steps":
            synth_steps = df
            # procedure-level process-class rollup (chemical vs physical)
            if len(df) and "process_class" in df.columns:
                pc = df.groupby("synth_id")["process_class"].agg(
                    n_steps="size",
                    n_chemical=lambda x: int((x == "chemical").sum()),
                    n_physical=lambda x: int((x == "physical").sum()),
                    n_unclassified=lambda x: int((x == "unclassified").sum()),
                ).reset_index()
                def _mix(r):
                    c, p = r["n_chemical"], r["n_physical"]
                    if c and p:
                        return "hybrid"
                    if p:
                        return "physical_only"
                    if c:
                        return "chemical_only"
                    return "unclassified"
                pc["process_mix"] = pc.apply(_mix, axis=1)
                synth = synth.merge(pc, on="synth_id", how="left")
                for col in ["n_steps", "n_chemical", "n_physical",
                            "n_unclassified", "process_mix"]:
                    synth[col] = synth[col].fillna(0 if col.startswith("n_") else "unclassified")
                synth.to_csv(OUT / "synthesis_procedures.csv", index=False)
            synth_steps.to_csv(OUT / "synthesis_steps.csv", index=False)
        else:
            synth_reag = df
            synth_reag.to_csv(OUT / "synthesis_reagents.csv", index=False)

    # ---------- manifest + report ----------
    report = {
        "papers": len(papers),
        "papers_with_txt": int(papers["txt_exists"].sum()),
        "papers_with_doi": int((papers["doi"] != "").sum()),
        "paper_facts": len(pf),
        "paper_facts_by_source": pf["fact_source"].value_counts().to_dict(),
        "paper_reported": len(rep),
        "adjudications": len(adj),
        "paper_compounds": len(pcdf),
        "paper_structures_links": len(bridge),
        "unique_structures_linked": int(bridge["structure_id"].nunique()) if len(bridge) else 0,
        "structure_details": len(det),
        "series": int(series_path.exists() and len(pd.read_csv(series_path, usecols=["series_id"])) or 0),
        "compounds": len(compounds),
        "conditions": len(conditions),
        "observations": len(obs),
        "obs_by_layer": obs["layer"].value_counts().to_dict(),
        "curated_observations": len(expanded),
        "synthesis_procedures": len(synth),
        "synthesis_procedures_orphan_paper": n_orph,
        "synthesis_steps": len(synth_steps),
        "synthesis_reagents": len(synth_reag),
    }
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    lines = ["# layered DB build report", ""]
    for k, v in report.items():
        lines.append(f"- {k}: {v}")
    # referential checks
    linked_sids = set(bridge["structure_id"]) if len(bridge) else set()
    known_sids = set(det["structure_id"])
    orphans = linked_sids - known_sids
    lines += ["", "## referential checks", "",
              f"- bridge structure_ids missing from structure_details: {len(orphans)}",
              f"- observations with paper_id not in papers.csv: "
              f"{int((~obs['paper_id'].isin(set(papers['paper_id']))).sum())}",
              f"- v1 observations missing paper_id: "
              f"{int((obs.loc[obs['layer']=='v1_curated','paper_id']=='').sum())}",
              f"- synthesis_procedures with paper_id not in papers.csv: {n_orph}"]
    (OUT / "build_report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\n".join(lines[-5:]))


if __name__ == "__main__":
    main()
