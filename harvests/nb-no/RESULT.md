# RESULT — `nb-no` (Nasjonalbiblioteket Norway)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** High-ROI, 100% commercial-clean (`PDM-1.0-NB`) 19c–20c Nordic music harvest. Wave 1 harvested **`290` verified music-only JPEGs (`98.53 MB`)** across **`44` works** (`236` `19c` [`81.4%`] + `54` `20c` [`18.6%`], `0` `<=18c`), with additional paginated PD slices ready via `--resume`.

## Verified Measured Counts (Wave 1, 2026-12-14)

| Metric | Count | Notes |
|---|---:|---|
| Verified PD works discovered | 49 | 50s discovery window (`api.nb.no`) |
| Works yielding music-only pages | 44 | Passed `check_music_page_sanity` |
| Verified music-only JPEGs on disk | 290 | `98.53 MB` (`max_dim=1600`, `Q=88`) |
| Era: `19c` | 236 | `81.38%` |
| Era: `20c` | 54 | `18.62%` (all `<= 1930`) |
| Orientation: portrait / landscape | 281 / 9 | `96.9%` / `3.1%` |
| Mean detected staves / barlines | 5.6 / 75.8 | Strong music-page density |
| Eval-blocklist / SHA-256 leakage | 0 | Checked vs `Vault-60`, `NorthStar v0.3`, `suite31_hw`, `gate20`, and `210,222` mega-corpus SHAs |
