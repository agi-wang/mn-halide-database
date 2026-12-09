# Data processing, modelling, and computation

This document describes the released entry points and their boundaries. The public database deliberately omits quotations, full-text evidence, personal contact details and restricted source attachments. It is sufficient for the reviewed baseline in `README.md`, but it is not a complete copy of the private collection. Paths below are relative to the workflow root. Keep privately supplied papers, evidence and outputs outside any public Git repository.

| Stage | Main released entry points | Inputs and limitations |
| --- | --- | --- |
| Acquire and extract | `download_cod_pool.py`, `integrate_cod_pool.py`, `pdf_to_text.py`, `extract_values.py`, `extract_values_incremental.py`, `extract_synthesis_steps.py` | COD metadata and CIFs; PDFs must be supplied with rights to use them. PDF conversion needs Poppler. The incremental extractor preserves existing IDs and requires an existing `02_extracted/values_long.csv`. It may produce source excerpts: treat all generated text as private until separately reviewed. |
| Review and merge | `readthrough_prepare_incremental.py`, `readthrough_batch_gen_v2.py`, `readthrough_merge_v2.py`, `readthrough_prepare_v3.py`, `readthrough_merge_v3.py`, `ingest_measurements_incremental.py`, `build_conditions.py`, `apply_phase2_review.py` | Requires local text, review decisions and evidence, which are not included. Outputs can contain quotations. Run only on a private working copy. `apply_phase2_review.py` is not safe to run wholesale on existing adjudicated tables; select and verify the intended decisions. Do not run a historical full rebuild over reviewed data. |
| Structures and features | `cif_sites.py`, `build_mn_site_geometry.py`, `build_geom_infer.py`, `featurize_cifs.py`, `cif_to_graph.py`, `build_crystal_ml_dataset.py`, `extract_fragments_smiles.py` | COD CIFs and, depending on the entry point, the original structural registry and metadata. The public CIFs omit contact emails and some files were recovered; their SHA-256 can differ from the original feature snapshots. Recompute and inspect any features when the structure inputs change. RDKit, Gemmi or PyTorch are needed for particular steps. |
| Curated targets | `build_canonical_expanded.py`, `build_training_set.py`, `build_layered_db.py`, `state_registry.py` | The original evidence and decision files are required to rebuild and audit the source dataset. The public CSVs intentionally have redacted evidence fields; they do not support a complete evidence-based rebuild. Identifiers, DOI/page, units and review/eligibility states remain available. |
| Models | `train_canonical_baseline.py`, `train_fragment_xgb.py`, `train_reviewed_graph_model.py`, `train_channel_baselines.py`, `train_ligand_field_d5.py`, `xgb_grouped_cv.py`, `analyze_mechanism.py` | Only the canonical baseline has all essential public model inputs bundled. Other models require feature matrices, graph caches, or evidence not all published here. Grouped evaluation is internal validation; predictions are not experimental observations. Some ligand-field variants and boundaries were selected after inspecting results. |
| Computation | `prepare_seven_crystals.py`, `run_seven_crystal_physics.py`, `run_green_pair_physics.py`, `run_pyscf_clusters.py`, `gen_orca_inputs.py`, `run_photophysics.py`, `build_photophysics.py` | Requires independently obtained calculation engines, input geometries, manifests and verified charge/spin. The ORCA input cards are historical unexecuted work, not calculated results. Historical exploratory scripts can make simplifying assumptions, including spin based on electron parity; inspect and validate before use. `protocols/photophysics.json` is a protocol, not a prediction or a completed run. |
| Audit | `verify.py`, `verify_handoff.py`, `verify_collected.py`, `verify_layered_db.py`, `audit_crystal_ml_dataset.py` | Original full-workspace checks expect files not published here and may write reports. Their previous results are not a successful rerun on this public release. Use `SHA256SUMS` from the database to check its files. |

## Local environments

The reviewed baseline uses `requirements-baseline.txt` and was reproduced on Python 3.9.6. `requirements-research.txt` lists additional Python packages observed in the local research environment; the optional collection of packages has not been verified as one combined environment. `requirements-physics.txt` records the separately observed Python 3.12.12 computation environment. The latter does not install external binaries and has not been validated as a fresh environment. PyTorch and platform-specific binary packages should be installed from their upstream instructions for the target machine.

For inspection without changing data:

```sh
python scripts/extract_values_incremental.py --help
python scripts/ingest_measurements_incremental.py --help
python scripts/readthrough_prepare_incremental.py --help
python scripts/train_ligand_field_d5.py --selfcheck  # also requires Gemmi
```

`--help` and the internal d5 self-check were run on the published code. They do not validate the full extraction, calculation, or prediction chain.

## External software and input ownership

- [COD](https://www.crystallography.net/cod/) is CC0; cite the structure and original publications. Its public-release CIFs in the parent directory are modified to remove contact details.
- [OpenMolcas](https://gitlab.com/Molcas/OpenMolcas) is independently licensed. `scripts/openmolcas.Dockerfile` pins the source revision and expects a separately obtained, hash-verified libwignernj source archive in the build context. A successful engine test does not establish a material prediction.
- [ORCA](https://www.faccts.de/orca/) has separate distribution and usage terms. Obtain it from its provider; no ORCA binaries or license credentials are included.
- xTB and other third-party software are obtained from their upstream projects under their respective licenses. No bundled binary is included.
- Raw PDF text, CCDC files, review notes and local credentials are not distributed. Outputs produced from privately obtained material must be reviewed and redacted before any publication.

Historical one-off operational scripts, private sample-specific scripts and scripts embedding unverified source text or internal identifiers are excluded. This is not a guarantee of complete historical reconstruction. The current public release does not include an independent external benchmark for the models.
