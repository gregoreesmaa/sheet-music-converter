# Progress — `kernscores-humdrum`

- **2026-11-18 (`corpus10x` Sourcing — `progress.md` L2529, `2026-11-18-corpus-10x-design.md` L46):**
  - Classified Humdrum/KernScores (`.krn`) as Tier-2 symbolic candidates (requiring one conversion step `.krn` → MEI/MusicXML).
  - After verifying `PDMX v8` (`254,035` engraved MusicXMLs on disk; `13,187` `rated_deduplicated`), **demoted direct KernScores (`kern.ccarh.org`), CPDL, and EsAC to stretch** (`0` files downloaded from `kern.ccarh.org`).
- **2026-12-04 (`MegaCorpus-Digital-15GB` Harvest — `scripts/harvest_mega_digital_sources.py`):**
  - Staged `10,570` total `.krn` works across `D:\tmp\mega_corpus_200gb\digital_sources\manifest.jsonl`:
    - `nifc_polish` (`8,910` `.krn`) & `nifc_chopin` (`512` `.krn`) → tracked in `harvests/nifc-polish-hw/`.
    - `music21_corpus` (`1,100` `.krn`) → tracked in `harvests/music21-corpus/`.
    - **`zenodo_haydn_op20` (`48` `.krn` works, `76` files, `1.37 MB`)** → staged in `D:\tmp\mega_corpus_200gb\digital_sources\remote\zenodo_haydn_op20`; **`46` works** selected into `render_balanced_manifest.jsonl`.
  - Built deterministic `.krn` → MusicXML conversion helpers (`music21.converter.parseData(..., format="humdrum")`) in `align_gold_via_bekern.py`, `harvest_nifc_polish_hw.py`, `harvest_bach_chopin_hw.py`, and `render_corpus100k_iter10.py`, and added `"kernscores"` to the `CC-BY-4.0` SPDX attribution map in `tmp-train/mvd/build_hwsim_v01019_5k.py` (L163).
- **Current Status (`2026-12-14`):** Direct `kern.ccarh.org` KernScores remains **untapped (`0` files downloaded, `0` rows in `uni_fullpage_v3_140m_v5.jsonl`)**. All `669` `.krn`/Humdrum-tagged rows in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` total rows) come from NIFC (`nifc_wave2`), not KernScores.
