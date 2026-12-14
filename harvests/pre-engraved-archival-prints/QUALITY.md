# Quality — `pre-engraved-archival-prints`

- **Quality Enum:** `PSEUDO_SINGLE_TEACHER` *(primary active archival-print labeled wave: `Wave 12` `526` single-teacher strict-gated rows; accompanied by `GOLD_VERIFIED` [`+26` Wave 12 GOLD + `v5` LilyPond/Mutopia/GOLD `2,453` rows], `UNLABELED_MUSIC_ONLY` [`44,496` raw / `23,436` house-balanced], and in-flight `PSEUDO_DUAL_TEACHER` [`EXP-D21`])*

## Measured Quality & Verification Gates
- **`Wave 12` Strict Multi-Staff Gate (`iter25_s2 4k`, `2bf874c`):**
  - `526 / 988` (`53.24%`) accepted; **`526 / 526` (`100.0%`)** retained by `prune_bad_real_hw.py` (`0` rejected).
  - **`526 / 526` (`100%`)** linked to verified digital XML twins (`1,333` `cat_exact` / `697` `comp_title` across the `2,030`-page queue).
  - Multi-staff distribution (`526`): `2-staff: 292 (55.5%)`, `3-staff: 96 (18.3%)`, `6-staff: 37 (7.0%)`, `4-staff: 22 (4.2%)`, `5-staff: 1`, `1-staff: 78` (**`85.2%` multi-staff**, `29.7%` `3+` staves).
  - Visual eyeball QA: **`9/9 PASS`** (`wave12_eyeball_contact_sheet.jpg`, exact visual staff-count match, `0` blanks/covers/double-spreads); **`26/26 PASS`** on blind-eyeball promoted `pre_engraved` GOLD subset.
- **House-Balanced Unlabeled Pool (`exp_l8_pre_engraved_house_balanced.jsonl`, `23,436` rows):**
  - Music-only pre-filtered (zero covers, blank pages, blank staves, unsplit double spreads).
  - Eval-leakage audit: `1,421` Vault-60 overlaps and `1` eval-blocklist overlap dropped → **`0` post-filter Vault-60 or eval overlap**.
  - Orientation & staff-tier balance: `63.8%` portrait (`14,962`) / `36.2%` landscape (`8,474`); `49.5%` `T6_large_band_orch` (`11,600`), `19.4%` `T5_ensemble` (`4,558`), `13.0%` `T3_keyboard` (`3,050`), `12.9%` `T1_solo` (`3,013`), `5.2%` `T4_quartet_satb` (`1,215`).
- **`v5` Certified `pre_engraved` Slice (`2,453` rows):**
  - Passes `audit_hw_variance.py --strict --v5-10d` (`EXIT 0`), `0` mislabels `[P0]`, `64.1%` photo (`1,572`) / `35.9%` clean (`881`).
  - Top certified sources: `lilypond_pdmx_w1_pdmx_curated` (`1,076`), `mutopia_wave1` (`945`), `lilypond_pdmx_w1_openscore_lieder` (`23`), `exp_u01_interior_gold_promoted_manifest` (`20`), `iter26_ng_pre` (`19`), `gold_dp_bekern_ranked_v1` (`16`), `megacorpus_gold_harvest_manifest` (`8`).
- **Known Hygiene Note:** In `Wave 10` (`real-hw-pseudolabels-v4-wave10`), `4/9` eyeballed tiles from `unlabeled_hw` were actually vintage 19c engraved prints; `repack_rlvr_10k.py` subsequently separated `megacorp_archival_prints_music_only.jsonl` (`44,496`) from pure-HW `rlvr_megacorp_unlabeled_10k.tar` (`10,000`) to prevent domain cross-contamination.
