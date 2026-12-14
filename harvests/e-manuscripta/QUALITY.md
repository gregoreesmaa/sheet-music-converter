# QUALITY — `e-manuscripta` (Swiss Archival Consortium)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY`
- **Assessment:** High-resolution archival IIIF scans (`CH-Zz`, `CH-Bu`, `CH-SO`), but **noisy upstream OAI-PMH `set=noten` metadata** that mixes correspondence/letters (e.g., Cosima Wagner `"1 Brief mit Umschlag an Hanns Fuchs"`) and non-music archival leaves with genuine music manuscripts.
- **Filtering & Contamination Findings:**
  - `manifest_all_fleets_music_only.jsonl` pruned `1,377 / 5,967` (`23.1%`) non-music/blank/cover pages, leaving `4,590` music-only pages (`417` works).
  - Hard-banned by default in `tmp-train/mvd/harvest_real_hw_pseudolabels.py` (`_HARD_BANNED_ARCHIVES`) after Wave 3 (`2026-12-02T22-50-ns-v4-wave3-t4`) showed excessive prose/printed/non-music noise (opt-in only via `--include-noisy-archives`).
  - Legacy `rism-pdm-hw-intl` (`300` pages) was quarantined (`docs/DATA_PROVENANCE_AND_LEGALITY.md §3.2`) because RISM MEI ground truth covered opening-staff incipits only, not full-page notation.
  - `5` works are sealed in `tmp-train/mvd/vault60_blocklist.json` (`1110775`, `1110783`, `1110848`, `fleet_05_emanuscripta_100358`, `fleet_05_emanuscripta_1106912`) for `NorthStar-Vault-60` negative-control / eval isolation — **must never be trained on**.
- **Label Status:**
  - `0` GOLD verified full pages.
  - `1` single-teacher pseudo-labeled row in `uni_fullpage_v3_140m_v5.jsonl` (`wave13_pure_hw_t4`).
  - `228` visually verified unlabeled pages packed in `rlvr_megacorp_unlabeled_10k.tar` + `450` verified unlabeled pages on disk in `D:\tmp\unlabeled-10k-real\intl_hw\`.
