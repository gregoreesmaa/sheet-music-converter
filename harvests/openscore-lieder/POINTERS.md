# Pointers — `openscore-lieder`

## Upstream Source
- **GitHub Repository:** `https://github.com/OpenScore/Lieder`
- **Pinned Commit:** `38c5db510224d9facdc4b08d741fc788cfb58ea8` (HEAD `2026-09-09`)

## Local Disk & Repo Corpus Paths
- **Full Upstream Git Clone:** `D:\tmp\openscore-lieder\` (`scores/`: `1,352` `.mscx`, `1,462` `.mscz`, `1,462` `.mxl`)
- **Repo Deduplicated Corpus:**
  - `data-gen/score-corpus/big500/` (`500` `.mscx`, `index.csv`) & `data-gen/score-corpus/big500-renders/` (`2,549` PNGs, `500` MusicXML)
  - `data-gen/score-corpus/mscx-5000/OpenScore-Lieder/` (`852` `.mscx`, `1,462` `.mscz`)
  - `data-gen/score-corpus/mscx-5000/SOURCES.md`, `overlap-big500.csv`, `composers-Lieder.csv`, `files-sha256.csv`
- **Eval-Safe Render Farm (`T3.2`):**
  - `data-gen/score-corpus/t32-corpus-manifest.json` (`2,076` selected Lieder files)
  - `data-gen/score-corpus/t32-renders/` (`89,047` PNG+SVG pages combined with SQ)
- **Rendered Image Pools on `D:\tmp\`:**
  - `D:\tmp\rerender_full\phase1_printed_10k\pages\`
  - `D:\tmp\iter20_prep\clamped_clean\` & `D:\tmp\iter20_prep\pd_printed\`
  - `D:\tmp\verovio_engraved_wave1\images\` & `images_photo\`
  - `D:\tmp\corpus100k\rendered_iter10\pages\`

## Active Training Manifests
- **Certified `v5` Manifest (`2,436` printed/pre-engraved rows):** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`
- **Previous `iter29` Manifest (`2,518` printed rows):** `D:\tmp\uni_fullpage_iter29.jsonl`

## Scripts, Compliance & Sibling Harvest Folders
- **Legal & Variance Auditor:** `tmp-train/mvd/audit_hw_variance.py` (hard-blocks `lc6245973`, `lc6198815`, `lc6990723`)
- **Legal Documentation:** `docs/DATA_PROVENANCE_AND_LEGALITY.md` (§2)
- **Related Harvest Folders (separate domains using Lieder symbolic scores):**
  - `harvests/hw-score-sim-synth/` (`10,647` synthetic-HW `v5` rows sourced from Lieder)
  - `harvests/openscore-hw-matches/` (`271` downloaded real-HW Lieder pages, `7`–`60` promoted `real_hw_gold`)
