# License — `pre-engraved-archival-prints`

## Commercial-Clean Legal Posture (`VARIANCE.md §6.1` & `DATA_PROVENANCE_AND_LEGALITY.md`)
All promoted and house-balanced `pre_engraved` pools strictly comply with the commercial-clean allowlist (`PDM-1.0`, `CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`) and dual-jurisdiction US/EU `life+70` floor (`composer_death_year <= 1950` and `lyricist_death_year <= 1950` for PD works). Zero BnF Gallica / `CC-BY-NC` / `DoReMi` / `©` rows are permitted.

## Measured License Breakdowns
1. **House-Balanced Pool (`exp_l8_pre_engraved_house_balanced.jsonl`, `23,436` rows):**
   - `PDM-1.0`: **`21,332`** (`91.02%`)
   - `CC0-1.0`: **`2,104`** (`8.98%`)
   - `unknown` / disallowed: **`0`** (`3` blocked Internet Archive rows dropped during hygiene; `358` raw rows missing `license` were verified via `license_spdx`).
2. **Raw Pruned Archival Prints (`megacorp_archival_prints_music_only.jsonl`, `44,496` rows):**
   - `PDM-1.0`: `42,220` (`94.88%`) · `CC0-1.0`: `2,275` (`5.11%`) · `CC-BY-4.0`: `1`.
3. **`Wave 12` Queue (`2,030` rows):**
   - `PDM-1.0`: `1,071` · `Public Domain (IMSLP / Internet Archive)`: `799` · `PDM 1.0 (Domena Publiczna)`: `154` · `Public Domain (Pre-1928 / Internet Archive)`: `5` · `CC0-1.0`: `1`.
4. **`v5` Certified `pre_engraved` (`2,453` rows):**
   - `CC0-1.0`: `907` · `PDM 1.0`: `837` · `CC-BY-4.0` / `CC-BY 4.0`: `367` · `Public Domain`: `192` · `CC-BY (3.0)`: `61` · `PDM-1.0`: `54` · `CC-BY (2.5)`: `35`.
   - `CC-BY` attributions (incl. NIFC / Mutopia / OpenScore) are tracked in `THIRD_PARTY_NOTICES.md` and emitted by `audit_hw_variance.py --emit-legal-ledger`.
