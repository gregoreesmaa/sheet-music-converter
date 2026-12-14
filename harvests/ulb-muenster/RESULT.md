# RESULT — `ulb-muenster` (ULB Münster)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** Verified commercial-clean (`100%` `PDM-1.0`) Westphalian/Münster Visual Library IIIF harvest. Waves 1+2 harvested **`11` verified music-only JPEGs (`5.15 MB`, `0` missing)** across **`3` works** (`4` `PDM-1.0` works discovered across Waves 1+2), with additional `ulbmshs` OAI-PMH / Visual Library slices available via `--resume`.

## Verified Measured Counts (Waves 1+2, 2026-12-14)

| Metric | Count | Notes |
|---|---:|---|
| Verified `PDM-1.0` works discovered (Wave 1 + Wave 2) | 4 | `3` Wave 1 + `1` Wave 2 (`sammlungen.ulb.uni-muenster.de`) |
| Works yielding music-only pages | 3 | `2` Wave 1 + `1` Wave 2 (passed `check_music_page_sanity`) |
| Verified music-only JPEGs on disk | 11 | `5.15 MB` (`max_dim=1600`, `Q=88`, `0` missing files) |
| Orientation: portrait / landscape | 8 / 3 | `72.7%` / `27.3%` |
| Mean detected staves / barlines | 6.0 / 70.6 | High music-page density |
| Eval-blocklist / SHA-256 leakage | 0 | Checked vs `Vault-60`, `NorthStar v0.3`, `suite31_hw`, `gate20`, and `210,565` mega-corpus SHAs |
