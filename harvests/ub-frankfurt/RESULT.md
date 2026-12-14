# RESULT — `ub-frankfurt` (UB Frankfurt)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** Verified commercial-clean (`100%` `PDM-1.0`) German music manuscript/score IIIF harvest. Waves 1+2 harvested **`80` verified music-only JPEGs (`38.68 MB`, `0` missing)** across **`14` works** (`17` `PDM-1.0` works discovered across Waves 1+2), with additional untapped Visual Library pages ready via `--resume`.

## Verified Measured Counts (Waves 1+2, 2026-12-14)

| Metric | Count | Notes |
|---|---:|---|
| Verified `PDM-1.0` works discovered (Wave 1 + Wave 2) | 17 | `9` Wave 1 + `8` Wave 2 (`sammlungen.ub.uni-frankfurt.de`) |
| Works yielding music-only pages | 14 | `7` Wave 1 + `7` Wave 2 (passed `check_music_page_sanity`) |
| Verified music-only JPEGs on disk | 80 | `38.68 MB` (`max_dim=1600`, `Q=88`, `0` missing files) |
| Orientation: portrait / landscape | 80 / 0 | `100%` portrait |
| Mean detected staves / barlines | 3.9 / 43.2 | Passed `check_music_page_sanity` |
| Eval-blocklist / SHA-256 leakage | 0 | Checked vs `Vault-60`, `NorthStar v0.3`, `suite31_hw`, `gate20`, and `210,565` mega-corpus SHAs |
