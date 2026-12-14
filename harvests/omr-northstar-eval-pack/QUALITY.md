# Quality — `omr-northstar-eval-pack`

- **Quality Enum:** `GOLD_VERIFIED` *(strictly **EVAL-ONLY** — `0` training rows, zero-leakage quarantined)*

## Ground-Truth Verification & Isolation Gates
- **100% Verified Ground Truth (`261` pages):**
  - **`241` `born_digital_canonical`** pages (`95` born-digital renders, `67` phone-photo renders/pilots/v0.3, `43` archival scans, `24` clean/photo negative controls, plus `12` archival/photo v0.3 variants) with canonical MusicXML GT.
  - **`20` `double_blind_human_adjudicated`** historical manuscript (`HWM`) pages (`10` clean scan + `10` phone photo) adjudicated by double-blind human verification.
- **Oracle Sanity Verification:** Full merged oracle reports verified on disk (`D:\tmp\northstar-eval-pack-v0.3\oracle_merged_v03.json`, `oracle_staging_capture_nc.json`, `oracle_staging_hwm_rep.json`).
- **Multi-Engraver Live Diagnostic Anchors:** Includes `28` live multi-engraver pages (`Verovio` Leipzig/Bravura/Petaluma `12`, `MuseScore 4` Leland/Bravura `8`, `LilyPond 2.24.4` `4`, `OSMD` Bravura `4`) plus `14` eval-only procedural seeds (`900001..900008`).
- **Cryptographic Zero-Leakage Guarantee:**
  - `eval_only: true` and explicit canary `omr-northstar:local-eval-pack-v0.3-merged-staging:2026-12-03:DO-NOT-TRAIN`.
  - Audited **`0`** matches in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`58,352` rows) and enforced as a `[P0]` `eval_leakage` CI blocker (`exit 2`) in `tmp-train/mvd/audit_hw_variance.py` (covering `v0.2`, `v0.3`, sibling `065-1-BH-004-violoncello`, and `NorthStar-Vault-60`).
