# RESULT — `ub-frankfurt` (UB Frankfurt)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** Verified commercial-clean (`100%` `PDM-1.0`) German music manuscript/score IIIF harvest. Wave 1 harvested **`43` verified music-only JPEGs (`22.45 MB`)** across **`7` works** (`9` `PDM-1.0` works discovered in 50s window), with additional untapped Visual Library pages ready via `--resume`.

## Verified Measured Counts (Wave 1, 2026-12-14)

| Metric | Count | Notes |
|---|---:|---|
| Verified `PDM-1.0` works discovered | 9 | 50s discovery window (`sammlungen.ub.uni-frankfurt.de`) |
| Works yielding music-only pages | 7 | Passed `check_music_page_sanity` |
| Verified music-only JPEGs on disk | 43 | `22.45 MB` (`max_dim=1600`, `Q=88`) |
| Orientation: portrait / landscape | 43 / 0 | `100%` portrait |
| Mean detected staves / barlines | 4.6 / 55.2 | Passed `check_music_page_sanity` |
| Eval-blocklist / SHA-256 leakage | 0 | Checked vs `Vault-60`, `NorthStar v0.3`, `suite31_hw`, `gate20`, and `210,222` mega-corpus SHAs |
