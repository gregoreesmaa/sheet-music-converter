# Third-Party Notices, Attributions & Disclaimers

This file summarizes third-party software licenses, dataset attributions, trademark disclaimers, and model-weight licensing boundaries for `sheet-music-converter`.

---

## Model Weights Notice

Trained neural network weights (`.onnx`, `.pt`) are NOT covered by the repository's source-code MIT license and are governed by a separate model license.

---

## Trademark Disclaimer

MuseScore is a registered trademark of Muse Group. This project is an independent, clean-room implementation of `.mscz` file-format interoperability and is not affiliated with, endorsed by, or sponsored by Muse Group.

---

## Rust Crate Dependencies

The Rust workspace crates in this repository are dual-licensed under `MIT OR Apache-2.0` and depend solely on permissively licensed third-party crates (zero GPL or AGPL runtime dependencies). Transitive crate licenses across the workspace include:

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

### CC-BY-4.0 (Attribution Required)
- **Fryderyk Chopin Institute (Narodowy Instytut Fryderyka Chopina / NIFC):**
  - `pl-wnifc/humdrum-polish-scores` — Humdrum Polish Scores corpus, licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).
  - `nifc-chopin-repo` — NIFC Chopin digital score repository, licensed under Creative Commons Attribution 4.0 International (CC-BY-4.0).

### CC0-1.0 (Public Domain Dedication — Courtesy Credits)
- **OpenScore** (OpenScore Lieder, OpenScore String Quartets, and related collections) — dedicated to the public domain under CC0-1.0.
- **Digital and Cognitive Musicology Lab (DCML, EPFL)** — annotated symbolic score corpora dedicated to the public domain under CC0-1.0.

### Public Domain Mark 1.0 (PDM 1.0) / CC0 — Archival Manuscript Digitizations
Historical handwritten music manuscript digitizations used for evaluation and archival research are sourced from public-domain institutional collections (PDM 1.0 / CC0):
- **SLUB Dresden** (Sächsische Landesbibliothek – Staats- und Universitätsbibliothek Dresden)
- **BSB Munich** (Bayerische Staatsbibliothek)
- **SBB Berlin** (Staatsbibliothek zu Berlin – Preußischer Kulturbesitz)
- **ÖNB Vienna** (Österreichische Nationalbibliothek)
- **Polona** (National Library of Poland / Biblioteka Narodowa)
- **e-manuscripta.ch** (Swiss archival manuscript platform)
- **Library of Congress** (Music Division digital collections)
