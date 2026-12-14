# Pointers — `openscore-orchestra`

## Upstream Sources
- **Primary GitHub Repository (OpenScore Orchestra / Hauptstimme):** `https://github.com/MarkGotham/Hauptstimme`
- **Related OpenScore / Computational Musicology Organization:** `https://github.com/OpenScore` & `https://github.com/MarkGotham/When-in-Rome`

## Local Disk & Manifest Status
- **Local Clone Path (Cloned `2026-12-14`):** `D:\tmp\mined_2026_12_14\openscore_orchestra\` (`96` `.mscz`, `96` full `.mxl`, `96` `_melody.mxl`)
- **Mined Ready-to-Train Outputs (`2026-12-14`):**
  - `D:\tmp\mined_2026_12_14\mined\openscore_orchestra\` (`images/`, `musicxml/`, `bekerns/`) — **`427` verified pages** (`96/96` works, `426` within `<= 3,950` tokens/page)
  - `D:\tmp\mined_2026_12_14\mined_manifest.jsonl` (`427` `openscore_orchestra` rows out of `1,084` total mined rows)
  - `D:\tmp\mined_2026_12_14\mine_digital_sources.py` (CPU-only multi-source Verovio + `resvg_py` + `assembly-serialize.exe bekern --full` miner)
- **Active Training Manifests (`0` rows — pending `iter32` promotion):**
  - `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`0` OpenScore Orchestra rows)
  - `D:\tmp\uni_fullpage_iter29.jsonl` (`0` OpenScore Orchestra rows)
- **Existing Non-OpenScore Orchestral Reference on Disk (for comparison):**
  - `D:\tmp\iter24_orchestral_boost\` (curated `PDMX` `6–12`-staff orchestral subsets: `i24_orch_8_12_pdmx_curated`, `i24_orch_6_7_pdmx_curated`)

## Repo Auditors & Related Harvest Folders
- **Legal & Variance Auditor:** `tmp-train/mvd/audit_hw_variance.py`
- **Legal Standard:** `docs/DATA_PROVENANCE_AND_LEGALITY.md`
- **Sibling OpenScore Harvest Folders:**
  - `harvests/openscore-lieder/`
  - `harvests/openscore-string-quartets/`
  - `harvests/openscore-hw-matches/`
