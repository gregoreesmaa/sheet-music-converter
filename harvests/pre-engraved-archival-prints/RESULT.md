# Result — `pre-engraved-archival-prints`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured Inventory Summary

| Sub-Pool / Artifact | Rows / Pages | Unique Works | Era Breakdown (`20c_21c` / `19c` / `<=18c` / `unk`) | Status |
|---|---:|---:|---|---|
| **Raw Pruned Archival Prints** (`megacorp_archival_prints_music_only.jsonl`) | `44,496` | — | `28,527` (`64.1%`) / `12,643` (`28.4%`) / `3,031` (`6.8%`) / `295` (`0.7%`) | On disk (unlabeled) |
| **House-Balanced Clean Pool** (`exp_l8_pre_engraved_house_balanced.jsonl`) | `23,436` | `1,738` (`14` houses) | `10,309` (`44.0%`) / `10,540` (`45.0%`) / `2,306` (`9.8%`) / `281` (`1.2%`) | Ready for `EXP-D21` / `EXP-L8` |
| **`Wave 12` XML-Twin Queue** (`wave12_pre_engraved_gold_queue.jsonl`) | `2,030` | `258` (`183` twins) | `839` (`41.3%`) / `918` (`45.2%`) / `273` (`13.4%`) / `0` | `988` decoded (`48.7%`) |
| **`Wave 12` Strict Accepted** (`manifest_wave12_pruned.jsonl`) | `526` | `<=258` (`100%` twins) | `118` (`22.4%`) / `326` (`62.0%`) / `82` (`15.6%`) / `0` | **PROMOTED** (`+26` GOLD) |
| **`NIFC` Engraved Wave 1** (`nifc_engraved_wave1_65_35.jsonl`) | `331` | — | `19c` Chopin/Polish editions | On disk (`65/35`) |
| **`v5` Certified `pre_engraved`** (`uni_fullpage_v3_140m_v5.jsonl`) | `2,453` | — | `1,211` (`49.4%`) / `558` (`22.7%`) / `678` (`27.6%`) / `6` (`0.2%`) | **ACTIVE IN `v5` SFT** |

## House Breakdown (`exp_l8_pre_engraved_house_balanced.jsonl`, `23,436` rows)
- `polona_pl`: `6,000` (`25.6%`, capped from `25,635` post-hygiene) · `internet_archive`: `5,238` (`22.4%`) · `mzk_czech_hw`: `4,624` (`19.7%`) · `wikimedia_commons`: `3,969` (`16.9%`) · `alvin_se`: `2,045` (`8.7%`) · `ub_frankfurt`: `918` (`3.9%`) · `wienbibliothek`: `292` (`1.2%`) · `mdc_catalonia`: `132` · `blb_karlsruhe`: `126` · `rism_onb`: `31` · `rism_sbb`: `25` · `ulb_darmstadt`: `20` · `e_manuscripta`: `12` · `bsb_munich`: `4`.

## Why `PARTIAL_ACTIVE`
`Wave 12` (`526` accepted, `+26` GOLD) and `2,453` `v5` `pre_engraved` rows are already promoted and certified, while `23,436` house-balanced plates are actively being decoded by **`EXP-D21` (`omr-exp-d21-preeng-s0`)** on Kaggle `2×T4` and queued for **`EXP-L8-Engraving-RLVR-100k`**.
