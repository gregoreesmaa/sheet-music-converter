# Third-Party Notices, Attributions & Disclaimers

This file summarizes third-party software licenses, dataset attributions, trademark disclaimers, and model-weight licensing boundaries for `sheet-music-converter`.

---

## Model Weights Notice

Trained neural network weights, checkpoints, ONNX computation graphs, vocabs, and model manifests ("UniOMR Model Artifacts") are governed exclusively by [`MODEL_LICENSE.txt`](MODEL_LICENSE.txt) (Proprietary — All Rights Reserved), while this repository's source code and documentation are governed by [`LICENSE`](LICENSE) (Proprietary — All Rights Reserved).

---

## Trademark Disclaimer

MuseScore is a registered trademark of Muse Group. This project is an independent, clean-room implementation of `.mscz` file-format interoperability and is not affiliated with, endorsed by, or sponsored by Muse Group.

---

## Rust Crate Dependencies

The in-repo Rust crates in this repository are Proprietary — All Rights Reserved (governed by [`LICENSE`](LICENSE)) and depend solely on permissively licensed third-party upstream crates (zero GPL or AGPL runtime dependencies). Transitive third-party crate licenses across the workspace include:

- `MIT`
- `Apache-2.0`
- `BSD-2-Clause` / `BSD-3-Clause`
- `ISC`
- `Zlib`
- `Unicode-3.0`
- `IJG`

Each crate retains its original copyright notices and license terms as distributed on crates.io and recorded in `Cargo.lock`.

---

## Offline-Only Training & Data-Preparation Tools (Not Shipped in Runtime)

The following external tools are used **strictly offline** during synthetic training-data generation and archival manuscript alignment (local/offline data-prep pipelines only) and are **never** linked into, bundled with, or required by the shipping Rust crates, WASM module, WebUI, or ONNX inference runtime:

- **Verovio** (RISM Digital Center) — licensed under **LGPL-3.0-or-later** (`GNU Lesser General Public License v3.0 or later`). Used offline via its standalone Python bindings to render MusicXML/MEI into SVG/PNG images for synthetic data generation and model-free GOLD bar-alignment helpers.
- **MuseScore 4** (Muse Group) — licensed under **GPL-3.0** (`GNU General Public License v3.0`). Invoked strictly offline as an external subprocess in `data-gen/score-render` to render clean MusicXML/MSCX training pages; never linked into or required by any converter or inference binary.
- **LilyPond** (The LilyPond Authors) — licensed under **GPL-3.0-or-later** (`GNU General Public License v3.0 or later`). Invoked strictly offline as an external subprocess in multi-engraver synthetic data-prep (`tmp-train/mvd/multi_engrave.py`) to diversify engraving styles; never linked into or required by any converter or inference binary.

---

## Training & Benchmark Data Attributions

For our full commercial-clean provenance policy, institutional allowlist, quarantine register, and EU AI Act Art. 53(1)(d) ledger format, see [`docs/DATA_PROVENANCE_AND_LEGALITY.md`](docs/DATA_PROVENANCE_AND_LEGALITY.md).

### CC-BY-4.0 (Attribution Required — [License Text](https://creativecommons.org/licenses/by/4.0/))
- **Fryderyk Chopin Institute (Narodowy Instytut Fryderyka Chopina / NIFC):**
  - `chopinscores.org` (`nifc-chopin-repo`) — NIFC Chopin digital score repository, licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).
  - `polishscores.org` (`pl-wnifc/humdrum-polish-scores`) — Humdrum Polish Scores corpus, licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).
- **Bach Chorales Figured Bass (`BCFB v1.0 / v2.0`):**
  - Yaolong Ju et al., *Bach Chorales Figured Bass* dataset (`BCFB v1.0/v2.0`), licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).
- **PDMX (Public Domain MusicXML):**
  - Phillip Long, Zachary Novack, Taylor Berg-Kirkpatrick, and Julian McAuley, *PDMX: A Large-Scale Public Domain MusicXML Dataset for Symbolic Music Processing* (arXiv:2409.10831; Zenodo record `14984509`), licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0) / public-domain symbolic scores.
- **`digital_scores_intl` CC-BY-4.0 Subset:**
  - **CSMD** (Zenodo record `20450425`) — licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).
  - **`Coimbra_Mass`**, **`Haydn_Op20`**, and **`Leone_Allemandes`** — symbolic score collections licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).

### CC0-1.0 (Public Domain Dedication — Courtesy Credits)
- **OpenScore** (OpenScore Lieder, OpenScore String Quartets, and **OSSQ-OMR**) — dedicated to the public domain under CC0-1.0.
- **Digital and Cognitive Musicology Lab (DCML, EPFL)** (including **DCML Bach Chorales** and annotated symbolic score corpora) — dedicated to the public domain under CC0-1.0.

### Public Domain Mark 1.0 (PDM 1.0) / CC0 — Archival Manuscript Digitizations & Metadata
Historical handwritten music manuscript digitizations and catalog metadata used for training, evaluation, and archival research are sourced from public-domain institutional collections (PDM 1.0 / CC0):
- **SBB Berlin** (Staatsbibliothek zu Berlin – Preußischer Kulturbesitz)
- **SLUB Dresden** (Sächsische Landesbibliothek – Staats- und Universitätsbibliothek Dresden)
- **BSB Munich** (Bayerische Staatsbibliothek)
- **ÖNB Vienna** (Österreichische Nationalbibliothek)
- **Polona** (National Library of Poland / Biblioteka Narodowa)
- **e-manuscripta.ch** (Swiss archival manuscript platform)
- **Library of Congress** (Music Division digital collections)
- **RISM** (Répertoire International des Sources Musicales — CC0-1.0 / PDM catalog metadata and allowlisted IIIF endpoints)
