# RESULT — `ulb-muenster` (ULB Münster)

- **Outcome Enum:** `PARTIAL_ACTIVE`
- **Summary Verdict:** Verified commercial-clean (`100%` `PDM-1.0`) Westphalian/Münster Visual Library IIIF harvest. Wave 1 harvested **`10` verified music-only JPEGs (`4.64 MB`)** across **`2` works** (`3` `PDM-1.0` works discovered in 35s window), with additional `ulbmshs` OAI-PMH / Visual Library slices available via `--resume`.

## Verified Measured Counts (Wave 1, 2026-12-14)

| Metric | Count | Notes |
|---|---:|---|
| Verified `PDM-1.0` works discovered | 3 | 35s discovery window (`sammlungen.ulb.uni-muenster.de`) |
| Works yielding music-only pages | 2 | Passed `check_music_page_sanity` |
| Verified music-only JPEGs on disk | 10 | `4.64 MB` (`max_dim=1600`, `Q=88`) |
| Orientation: portrait / landscape | 8 / 2 | `80.0%` / `20.0%` |
| Mean detected staves / barlines | 6.3 / 75.7 | High music-page density |
| Eval-blocklist / SHA-256 leakage | 0 | Checked vs `Vault-60`, `NorthStar v0.3`, `suite31_hw`, `gate20`, and `210,222` mega-corpus SHAs |
