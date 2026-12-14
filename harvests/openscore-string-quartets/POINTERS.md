# Pointers — `openscore-string-quartets`

## Upstream Source
- **GitHub Repository:** `https://github.com/OpenScore/StringQuartets`
- **Pinned Commit:** `2614b0b2958dd1ce3f52e172a43e5f4d0e29570f` (HEAD `2026-10-06`)

## Local Disk & Repo Corpus Paths
- **Full Upstream Git Clone:** `D:\tmp\openscore-sq-repo\` (`scores/`: `122` `.mscx`, `74` `.mscz`, `196` `.mxl`, `980` `.pdf`)
- **Repo Deduplicated Corpus:**
  - `data-gen/score-corpus/mscx-5000/OpenScore-StringQuartets/` (`122` `.mscx`, `74` `.mscz`)
  - `data-gen/score-corpus/mscx-5000/SOURCES.md`, `composers-StringQuartets.csv`, `files-sha256.csv`
- **Eval-Safe Quartet Staging & Renders:**
  - `data-gen/score-corpus/sq-stage-exclusion-report.json` (`26` excluded, `170` available, `70` picked)
  - `data-gen/score-corpus/sq-stage-in/` (`70` `.mscx`)
  - `data-gen/score-corpus/sq-renders/` (`3,209` PNGs, `3,209` SVGs, `69` MusicXML)
  - `data-gen/score-corpus/t32-corpus-manifest.json` (`170` selected quartet files) & `data-gen/score-corpus/t32-renders/`
- **Rendered Image Pools on `D:\tmp\`:**
  - `D:\tmp\iter20_prep\clamped_clean\` (`sq*` multi-font renders)
  - `D:\tmp\iter20_prep\pd_printed\photo_pages\`
  - `D:\tmp\rerender_full\phase1_printed_10k\pages\` (`malerlab_ossq_omr` renders)

## Active Training Manifests
- **Certified `v5` Manifest (`549` printed rows):** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`
- **Previous `iter29` Manifest (`564` printed rows):** `D:\tmp\uni_fullpage_iter29.jsonl`

## Scripts & Sibling Harvest Folders
- **Legal & Variance Auditor:** `tmp-train/mvd/audit_hw_variance.py`
- **Related Harvest Folders (separate domains using StringQuartets symbolic scores):**
  - `harvests/hw-score-sim-synth/` (`2,918` synthetic-HW `T4_quartet_satb` `v5` rows sourced from StringQuartets)
  - `harvests/openscore-hw-matches/` (`96` downloaded real-HW quartet pages across `8` works, `3` promoted `real_hw_gold`)
