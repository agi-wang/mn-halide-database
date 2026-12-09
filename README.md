# Mn halide crystal and photophysical database

A curated collection of Mn-containing halide structures, compounds and literature-extracted properties. The tables contain the curated scientific data, exported as CSV with a public-release redaction of text and personal contact details. The snapshot reflects the local files last updated through November 2026; individual tables have different update dates.

## Data

| File | Rows | Contents |
| --- | ---: | --- |
| `data/structures.csv` | 4,705 | Structure registry and structural metadata |
| `data/compounds.csv` | 5,980 | Compound registry |
| `data/conditions.csv` | 1,025 | Measurement conditions |
| `data/measurements.csv` | 12,194 | Extracted measurements, provenance, review and eligibility fields |
| `data/series.csv` | 649 | Members of substitution series |
| `data/reviewed_structure_properties_expanded.csv` | 185 | Current reviewed structure–property observations (71 structures) |
| `data/reviewed_structure_properties.csv` | 103 | Historical reviewed observation set (49 structures) |
| `data/compounds.cif_registry.csv` | — | Compound-to-CIF registry |
| `structures/cifs/` | 4,938 files | Locally collected COD CIF files, named by COD identifier |

CSV files retain their original columns, scientific values, review states, DOI/page references and identifiers. Selected evidence quotations and free-text notes are blank in this public version; a small number of temperature descriptions have been normalized. Blanks in redacted columns must not be interpreted as missing in the source. The measurements table includes unassigned, rejected, duplicate and otherwise ineligible entries; filter using the recorded review and eligibility fields. A reviewed record is not automatically suitable for every analysis. Some paths point to local source material not included in this release. Consult the cited DOI and original publication for conditions and interpretation. Different counts represent different entities and should not be interchanged.

## Sources and scope

Structural files originate from the [Crystallography Open Database](https://www.crystallography.net/cod/), whose data are dedicated to the public domain under CC0. Contact emails were removed from 237 CIFs, and contact-author, phone, fax and address fields were removed from 270 CIFs (273 distinct CIFs in total); author attribution and atomic coordinates were verified unchanged. `CIF_PRIVACY.csv` records the email-redaction hashes and `CIF_CONTACT_PRIVACY.csv` records the subsequent contact-field redaction hashes. Where both apply, the latter starts from the former’s public hash. COD CIFs can still contain public source provenance, including author names, bibliographic metadata and COD processing paths. Literature-derived observations retain DOI and evidence information where available. Four locally held CCDC-source CIF files are not redistributed here; entries referring to them remain in the tables. Publisher PDFs, full texts, supplementary files and evidence images are not included. Citation and use of third-party material remain subject to their own terms.

The dataset covers Mn-containing halide materials, not exclusively Mn–Br compounds. It contains experimental observations and review metadata, including unresolved or excluded values; do not treat all records as validated measurements or model predictions. Missing experimental conditions are left missing.

## License

The original selection, arrangement and curation contributed by this project are available under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). COD CIF files retain the COD CC0 dedication. Project-authored code under `workflow/` is licensed separately under [MIT](workflow/LICENSE); the bundled feature snapshot is CC BY 4.0, subject to source rights. Publication quotations and unverified evidence excerpts are excluded from this public release. Other third-party material retains its own terms. Please cite this repository, the COD, and the original publications when using the data.

## Download, verify, and read

```sh
git clone https://github.com/agi-wang/mn-halide-database.git
cd mn-halide-database
# macOS / Linux with Perl shasum:
shasum -a 256 -c SHA256SUMS
# Alternatively, on Linux: sha256sum -c SHA256SUMS
python3 - <<'PY'
import csv
from pathlib import Path
root = Path('.')
with (root / 'data/structures.csv').open(encoding='utf-8-sig', newline='') as f:
    for row in csv.DictReader(f):
        # cif_path records the original project path. The repository stores
        # available COD CIFs under structures/cifs/ instead.
        cif = root / 'structures/cifs' / Path(row['cif_path']).name
        if cif.is_file():
            print(row['structure_id'], cif)
            break
PY
```

The SHA-256 file covers the release files but not itself. A Git clone verifies transfer through Git and the checksum list provides a separate content check. The checkout is approximately 1.1 GB; paths in the tables are provenance from the source project, not all valid paths in this repository.

## Table relationships and cautions

`structures.structure_id` identifies structures; `structures.compound_id` links to `compounds.compound_id`. `measurements.compound_id` and `measurements.structure_id` link to those registries when populated. `series` lists members and may have missing structure or condition identifiers. Conditions are not always one-to-one: use the documented scope and evidence fields, and do not infer experimental conditions from an unrelated row. `reviewed_structure_properties_expanded.csv` is the current reviewed observation snapshot; the smaller `reviewed_structure_properties.csv` is the older scope. Values, units, review status, identity, duplicate status and target eligibility should all be considered before analysis. The table `compounds.cif_registry.csv` is a historical registry snapshot, not the current complete compound table.

## CIF source recovery and limitations

The first release contained nine truncated CIFs. The current files `1560729`, `7062874`, `7116950`, `7116951`, `7130042`, `7130043`, `7244315`, `7711028`, and `7718334` were replaced with complete files retrieved from a [CC0 COD snapshot dated 2026-07-06](https://huggingface.co/datasets/LMucko/crystallography-open-database/tree/7d0b1c92860e8092ac469c6d3780f9666c305692). Each truncated file exactly matched the beginning of its replacement. `CIF_RECOVERY.csv` records old and new hashes, lengths and checks; the unavailable suffix of the truncated file cannot be compared. All 4,938 current CIFs parse with Gemmi 0.7.5; this syntax check is not scientific validation. Source-project tables and model results have not been recalculated after the replacement. Four CCDC-source CIFs remain deliberately omitted; their identifiers remain in the tables.

Research code and a reproducible grouped baseline are in [workflow/](workflow/README.md). The workflow does not include restricted source papers, all historical inputs, or third-party calculation engines.

## Public-release redaction

The public CSVs retain column names so existing tools can read them. Evidence quotations, source contexts, evidence JSON containing quotations, and free-text notes that could contain excerpts have been blanked. This is a release redaction, not a change to the private source data or a finding that the underlying evidence is absent. `REDACTION_SUMMARY.json` lists the affected columns and counts. DOI, page, experimental values, units, identifiers, review and eligibility status are retained. One verbose temperature expression was normalized to `room_temperature` in three measurement tables and the conditions table; nested original-condition temperature text was omitted. Consult original sources for the full evidence.

The source project and previous public Git history contained quotations and contact details; this release uses a new repository history. If you cloned an earlier release, clone this repository again instead of pulling across the unrelated histories. Previously downloaded copies and third-party caches cannot be recalled.
