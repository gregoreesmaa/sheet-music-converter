# License — `slub-dresden`

## Commercial-Clean Legal Proof

- **Allowlist Status:** Explicitly **Allowed** in `docs/DATA_PROVENANCE_AND_LEGALITY.md` (§3.1): `SLUB Dresden (D-Dl)` — `PDM 1.0 / CC0-1.0`.
- **ToS Audit (`ATTRIBUTION_fleet_02.md`):** SLUB Dresden IIIF Presentation v2 API verified per-manifest for `PDM-1.0` / `CC0-1.0` / `CC-BY-4.0`; SLUB Open Data permits unrestricted commercial reuse of Public Domain Mark works (`http://creativecommons.org/publicdomain/mark/1.0/`).
- **Verified License Counts:**
  - `fleet_02_slub` (`39,187` pages): `100.0%` `PDM-1.0` (`commercial_use_allowed = true`, `composer_death_year <= 1950`, `lyricist_death_year <= 1950`).
  - `hw_scale_100x\archive_slub` (`2,230` pages): `100.0%` `PDM 1.0`.
  - Active `uni_fullpage_v3_140m_v5.jsonl` (`178` rows): `100.0%` `PDM-1.0` (`PDM-1.0`: `174`, `PDM 1.0`: `4`).

## Skipped / Quarantined

- **Zero Quarantined Leaks:** Zero BnF Gallica, zero `CC-BY-NC` / `ND` / `SA` / `InC`, zero post-1950 composers or lyricists/poets, zero eval-set overlap (`suite31_hw`, `gate20`, `OMR-NorthStar`, `mozart-k458`; `rism_pre_eval_blocked = 0` in `archive_slub`), and zero cross-fleet duplicates (enforced atomically via `global_ledger.sqlite`).
- **Skipped at Harvest:** Any SLUB IIIF manifest lacking an explicit `PDM-1.0` / `CC0-1.0` / `CC-BY-4.0` rights URI or failing the `death <= 1950` check is rejected prior to download (exact per-manifest reject histogram for `fleet_02_slub` unrecorded in `summary_fleet_02.json`).
