# License — `kernscores-humdrum`

- **Commercial Training Allowed:** **CONDITIONAL — Per-Collection Verification Required (`CC-BY-4.0` / `CC0-1.0` / `PDM-1.0` subsets only)**
- **Upstream Licenses:**
  - **KernScores (`kern.ccarh.org` / CCARH):** Mixed per-collection terms across CCARH/MuseData/KernScores contributors (some collections are explicit `CC0`/`PD` or `CC-BY`, while older MuseData/EsAC subsets carry research-only or non-commercial restrictions). Before any future download from `kern.ccarh.org`, each sub-collection MUST pass per-file license verification (`commercial_use_allowed: true`, zero `NC`/`ND`, `composer_death_year <= 1950`, `lyricist_death_year <= 1950`) and record the 14-field legal chain (`docs/DATA_PROVENANCE_AND_LEGALITY.md` §4).
  - **`zenodo_haydn_op20` (Zenodo `1095630`, `48` `.krn` works):** Verified **`CC-BY-4.0`** (Joseph Haydn, d. `1809 <= 1950`; attribution required: *"Joseph Haydn String Quartets Op. 20 Dataset (CC-BY-4.0, Zenodo 1095630)"*).
  - **NIFC Humdrum repos (`nifc_polish`, `nifc_chopin`):** Verified **`CC0-1.0` / `CC-BY-4.0`** (tracked in `harvests/nifc-polish-hw/LICENSE.md`).
- **CI Attribution Mapping:** `tmp-train/mvd/build_hwsim_v01019_5k.py` (L163) pre-maps `"kernscores"` to `CC-BY-4.0` so any future `CC-BY-4.0` KernScores subset automatically propagates attribution.
