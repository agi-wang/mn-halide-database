#!/usr/bin/env python3
"""Verification for 03_curated/layered/ — referential integrity + coverage.

Run: python3 scripts/verify_layered_db.py
Writes 03_curated/layered/verification.md; exit 0 always (report-style).
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
L = ROOT / "03_curated" / "layered"

papers = pd.read_csv(L / "papers.csv", dtype=str, keep_default_na=False)
parse = pd.read_csv(L / "paper_parse.csv", dtype=str, keep_default_na=False)
facts = pd.read_csv(L / "paper_facts.csv", dtype=str, keep_default_na=False)
bridge = pd.read_csv(L / "paper_structures.csv", dtype=str, keep_default_na=False)
det = pd.read_csv(L / "structure_details.csv", dtype=str, keep_default_na=False)
obs = pd.read_csv(L / "observations.csv", dtype=str, keep_default_na=False)
cur = pd.read_csv(L / "curated_observations.csv", dtype=str, keep_default_na=False)
series = pd.read_csv(L / "series.csv", dtype=str, keep_default_na=False)

checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


pids = set(papers["paper_id"])
sids = set(det["structure_id"])
cids = set(pd.read_csv(L / "compounds.csv", usecols=["compound_id"],
                       dtype=str)["compound_id"])

# ---- referential integrity ----
check("obs.paper_id ⊆ papers", set(obs["paper_id"]) <= pids,
      f"orphans={len(set(obs['paper_id'])-pids)}")
check("facts.paper_id ⊆ papers", set(facts["paper_id"]) <= pids,
      f"orphans={len(set(facts['paper_id'])-pids)}")
check("bridge.paper_id ⊆ papers", set(bridge["paper_id"]) <= pids,
      f"orphans={len(set(bridge['paper_id'])-pids)}")
miss_s = set(bridge["structure_id"]) - sids
check("bridge.structure_id ⊆ structure_details", not miss_s,
      f"missing={sorted(miss_s)[:8]} (CCDC-only pending ingest is expected)")
check("bridge.compound_id ⊆ compounds or empty",
      set(bridge.loc[bridge["compound_id"] != "", "compound_id"]) <= cids)
series_sids = set(series.loc[series["structure_id"] != "", "structure_id"])
check("series.structure_id ⊆ structure_details (non-empty)",
      series_sids <= sids,
      f"orphans={sorted(series_sids - sids)[:8]}")
check("obs.structure_id ⊆ structure_details or empty",
      set(obs.loc[obs["structure_id"] != "", "structure_id"]) <= sids | {""},
      f"orphans={len(set(obs.loc[obs['structure_id']!='','structure_id'])-sids)}")
check("obs.compound_id ⊆ compounds or empty",
      set(obs.loc[obs["compound_id"] != "", "compound_id"]) <= cids | {""})

# ---- uniqueness of keys ----
check("papers.paper_id unique", papers["paper_id"].is_unique)
check("obs.obs_key unique", obs["obs_key"].is_unique)
check("bridge (paper_id,structure_id) unique",
      not bridge.duplicated(["paper_id", "structure_id"]).any())
check("det.structure_id unique", det["structure_id"].is_unique)

# ---- coverage stats ----
n_papers_txt = int((papers["txt_exists"] == "1").sum())
n_with_obs = obs["paper_id"].nunique()
n_with_struct = bridge["paper_id"].nunique()
n_v1_linked = int((obs.loc[obs["layer"] == "v1_curated", "structure_id"] != "").sum())
n_cur_link = int((cur["structure_id"].fillna("").astype(str) != "").sum())

stats = {
    "papers": len(papers),
    "papers_with_txt": n_papers_txt,
    "papers_with_obs": n_with_obs,
    "papers_with_structures": n_with_struct,
    "papers_with_facts": facts["paper_id"].nunique(),
    "structures_in_details": len(det),
    "structures_linked_to_papers": bridge["structure_id"].nunique(),
    "obs_total": len(obs),
    "obs_v1_curated": int((obs["layer"] == "v1_curated").sum()),
    "obs_v2_raw": int((obs["layer"] == "v2_raw").sum()),
    "obs_v3_raw": int((obs["layer"] == "v3_raw").sum()),
    "v1_obs_with_structure": n_v1_linked,
    "v1_obs_with_compound": int((obs.loc[obs["layer"] == "v1_curated",
                                           "compound_id"] != "").sum()),
    "v1_obs_with_evidence_quote": int((obs.loc[obs["layer"] == "v1_curated",
                                                 "evidence_quote"] != "").sum()),
    "curated_obs": len(cur),
    "curated_obs_with_structure": n_cur_link,
    "series": len(series),
    "paper_facts": len(facts),
}

# v1 curated: every row should have paper_id + property + value
v1 = obs[obs["layer"] == "v1_curated"]
check("v1 rows have property+value",
      ((v1["property"] != "") & (v1["value_raw"] != "")).all())
check("v1 rows have paper_id", (v1["paper_id"] != "").all())

# curated observations joinable to L9
cur_ids = set(cur["measurement_id"])
v1_ids = set(v1["legacy_id"])
check("curated.measurement_id ⊆ v1 legacy_ids", cur_ids <= v1_ids,
      f"missing={len(cur_ids - v1_ids)}")

lines = ["# layered DB verification", ""]
lines.append("## checks")
for name, ok, detail in checks:
    lines.append(f"- [{'PASS' if ok else 'FAIL'}] {name} {detail}")
lines += ["", "## coverage", ""]
for k, v in stats.items():
    lines.append(f"- {k}: {v}")
n_fail = sum(1 for _, ok, _ in checks if not ok)
lines += ["", f"**{len(checks)-n_fail}/{len(checks)} PASS**"]
(L / "verification.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
