# Mn halide research workflow

Research code for extracting and reviewing literature measurements, deriving crystal descriptors, grouped machine-learning evaluation, and preparing crystal / molecular calculations. The parent directory contains the curated database CSVs and COD structures. This release contains 95 selected pipeline scripts and their local Python-module dependencies; it does not contain every historical research or operational script. See [WORKFLOW.md](WORKFLOW.md) for stages, environments, prerequisites and reproducibility limits.

## Reproduce the reviewed baseline

Python 3.9.6 and the versions in `requirements-baseline.txt` were used for the check below. A full clone of this repository is large (approximately 1.1 GB when checked out). The commands below assume a macOS or Linux shell with symbolic-link support; Windows users can use WSL.

```sh
git clone https://github.com/agi-wang/mn-halide-database.git
cd mn-halide-database/workflow
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-baseline.txt
mkdir -p 03_curated 01_structures
ln -s ../../data 03_curated/collected
ln -s ../../structures/cifs 01_structures/cifs
python scripts/train_canonical_baseline.py
```

Output is written to `04_models/canonical_baseline/`. This command trains grouped baselines and can take several minutes. Grouping prevents shared paper, structure or geometry from crossing folds; family evaluation also groups related families. The supplied `05_deliverables/cif_screen/` files are a reduced input snapshot for the 71 structures in the reviewed observation table, not the full structure library. The family table and input schema are also provided. On this snapshot, data preparation yields 178 eligible Mn-channel observations in 65 structures, including 75 emission observations. Emission Ridge leave-paper / leave-family MAE was 23.87 / 24.30 nm in the source project; results should be compared with the same inputs and software versions. Predictions are not measurements and no independent external validation is claimed.

Public database CSVs have evidence and free-text fields redacted; this does not change the baseline input matrix, but means evidence-based source reconstruction requires authorized private materials. The database table's original `cif_path` values use `01_structures/cifs/`; the link above makes those paths available. Four CCDC CIFs are not redistributed; the database README records that limitation. The nine COD files that were truncated in the initial database release have been replaced with complete files from an earlier COD snapshot. They do not occur in the reviewed observation set. Consult the database README and CIF_RECOVERY.csv for provenance and limitations.

## Workflow map and limits

- **Extraction and curation:** `extract_values.py`, `link_papers.py`, `build_conditions.py`, `readthrough_prepare_v3.py`, `readthrough_merge_v3.py`, and `build_canonical_expanded.py`. Full-text PDFs, extracted text, review packages and human decisions are not included; a user must provide materials they may use. Do not run historical full rebuilds over adjudicated data.
- **Structures and features:** `cif_sites.py`, `cif_to_graph.py`, `build_crystal_ml_dataset.py`, and `extract_fragments_smiles.py`. Full graph and descriptor inputs are not included; further dependencies and reference files are required.
- **Models:** `train_canonical_baseline.py`, `train_fragment_xgb.py`, `train_reviewed_graph_model.py`, `train_channel_baselines.py`, and `train_ligand_field_d5.py`. Only the canonical baseline has its essential reduced input snapshot bundled here. Other model scripts need their documented upstream artifacts and additional packages.
- **Calculations:** `prepare_seven_crystals.py`, `run_seven_crystal_physics.py`, `gen_orca_inputs.py`, `run_photophysics.py`, `build_photophysics.py`, and `openmolcas.Dockerfile`. These depend on external engines, local inputs and prior evidence; ORCA is separately licensed. No quantum software binary, credentials, publisher PDF or CCDC CIF is distributed. Engine validation is not a validated material prediction.
- **Checks:** `audit_crystal_ml_dataset.py`, `verify_collected.py`, `state_registry.py`, and `loop_status.py` refer to the original full project layout and are not standalone checks of this reduced release.

Beyond the baseline, inspect each script's inputs and outputs before running it. Some historic scripts overwrite outputs, need optional dependencies or expect the original directory tree. This repository is a code release, not a fully self-contained reproduction of every historic result.

## Data and software rights

Project-authored source code is under the MIT license in `LICENSE`. The bundled derived feature snapshot is made available under CC BY 4.0, subject to the rights of underlying sources. COD CIFs in the parent directory retain COD's CC0 terms. Publication text and quotations, other third-party material, and external software retain their own terms. Users must obtain access independently where required. Do not commit credentials or restricted source documents.

## Calculation protocol and model self-check

`protocols/photophysics.json` preserves the conditional photophysics protocol and its evidence gates. The source scripts expect it at `04_models/photophysics/protocol.json`; place a copy there when preparing a run. It is not a calculation result, and a protocol alone does not supply the required reference-state inputs or validated rates.

The d5 model's internal free-ion and ligand-field checks can be run with the baseline dependencies plus `gemmi==0.7.5`:

```sh
pip install gemmi==0.7.5
python scripts/train_ligand_field_d5.py --selfcheck
```

A passing self-check verifies those internal mathematical identities, not the accuracy of emission predictions. Running the full d5 fit requires additional source evidence and artifacts described in the script.
