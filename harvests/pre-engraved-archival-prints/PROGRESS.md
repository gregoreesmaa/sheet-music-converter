# Progress — `pre-engraved-archival-prints`

## Timeline & Completed Milestones
1. **Mega-Corpus Music-Only Prune (`2026-12-05`):** Extracted **`44,496`** verified music-only archival print pages (`megacorp_archival_prints_music_only.jsonl`, `85.4 MB`) out of the `250,314`-page Mega-Corpus scan (`210,222` music pages kept overall).
2. **`Wave 12` Pre-Engraved XML-Twin Harvest (`2026-12-05`, `PROMOTE`):** Queued **`2,030`** archival print pages (`258` works, `183` verified XML twins) on Kaggle `2×T4` FP16 using `iter25_s2 step_004000_ema.pt` (`3.60h` / `215.99 min`). Decoded **`988`**, accepted **`526`** (`53.24%` strict multi-staff accept rate), retained **`526 / 526` (`100.0%`)** after `prune_bad_real_hw.py`, and promoted **`+26`** blind-eyeball spotless `pre_engraved` GOLD pages (`26/26 PASS`, `88.5%` `19c–20c`).
3. **House-Balanced Pool Build (`2026-12-06`, `EXP-L8` / `EXP-D21` Prep):** Filtered `44,496` raw pages → `43,071` after hygiene (dropped `1,421` Vault-60 overlaps, `1` eval-blocklist overlap, `3` blocked licenses) → **`23,436` house-balanced pages** across **`14` archive houses** and **`1,738` unique works** (`exp_l8_pre_engraved_house_balanced.jsonl`, `max_per_source=6,000`, `0` eval/Vault-60 overlap, `0` unknown/disallowed licenses).
4. **Auxiliary Engraved Waves & `v5` Manifest Promotion (`2026-12-06..13`):**
   - `nifc_engraved_wave1`: **`331`** pages (`65/35` photo-paired); `nifc_engraved_wave2`: `2` smoke rows.
   - `verovio_engraved_wave1`: **`1,800`** pages (`1,692` PDMX curated + `54` OpenScore Lieder + `5` Bach chorales in `v5` `printed`).
   - Certified in **`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`**: **`2,453`** `domain="pre_engraved"` rows (`4.20%` of `58,352`-row corpus; `1,572` photo / `881` clean), plus `408` in earlier `iter29` manifest.
5. **Active / Queued Workstreams (`2026-12-13..14`):**
   - **`EXP-D21` (`omr-exp-d21-preeng-s0`):** Dual-teacher (`EXP-L5c 200` × `EXP-L6b`) consensus decoding **LIVE** on Kaggle `2×T4` (`$0 / 0 CU`), targeting `15k–25k` high-agreement pages + `hw-gold-harvest` forced alignment.
   - **`EXP-L8-Engraving-RLVR-100k`:** Formalized & queued (`PLAN.md`) for Colab A100 (deferred to Jan 2027+ per December `0.00` CU rule).
