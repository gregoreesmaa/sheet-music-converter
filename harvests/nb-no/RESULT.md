# RESULT — `nb-no` (Nasjonalbiblioteket Norway)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** High-ROI, 100% commercial-clean (`PDM-1.0-NB`) 19c–20c Nordic music harvest. Waves 1+2 harvested **`535` verified music-only JPEGs (`185.82 MB`, `0` missing)** across **`70` works** (`473` `19c` [`88.4%`] + `62` `20c` [`11.6%`], `0` `<=18c`, `0` `unknown`), with additional paginated PD slices ready via `--resume`.

## Verified Measured Counts (Waves 1+2, 2026-12-14)

| Metric | Count | Notes |
|---|---:|---|
| Verified PD works discovered (Wave 1 + Wave 2) | 81 | `49` Wave 1 + `32` Wave 2 (`api.nb.no`, `completed_works` skip) |
| Works yielding music-only pages | 70 | `44` Wave 1 + `26` Wave 2 (passed `check_music_page_sanity`) |
| Verified music-only JPEGs on disk | 535 | `185.82 MB` (`max_dim=1600`, `Q=88`, `0` missing files) |
| Era: `19c` | 473 | `88.41%` |
| Era: `20c` | 62 | `11.59%` (all `<= 1930`) |
| Orientation: portrait / landscape | 504 / 31 | `94.2%` / `5.8%` |
| Mean detected staves / barlines | 5.5 / 69.7 | Strong music-page density |
| Eval-blocklist / SHA-256 leakage | 0 | Checked vs `Vault-60`, `NorthStar v0.3`, `suite31_hw`, `gate20`, and `210,565` mega-corpus SHAs |
