# Quality — `slub-dresden`

**Quality Enum:** `PSEUDO_SINGLE_TEACHER`

## Active Training Manifest (`uni_fullpage_v3_140m_v5.jsonl`) Breakdown (`178` rows)

| Quality Tier / Source | Count | Share | Notes |
|---|---:|---:|---|
| **`real_hw_pseudo` — Single-Teacher Noisy Student** | `168` | `94.4%` | `wave13_pure_hw_t4` (`131`), `wave9_multistaff_t4` (`15`), `wave10_megacorp_t4` (`13`), `wave11_gold_t4` (`8`), `wave8_multistaff_t4` (`1`) |
| **`real_hw_pseudo` — Dual-Teacher Consensus** | `2` | `1.1%` | `wave14a_dual_teacher_consensus_iter25_4k_expl5b_200` (`2`) |
| **`real_hw_gold` — Eyeball-Verified Near-Gold (Bach WTC)** | `3` | `1.7%` | `near_gold_eyeball_asis:bach_slub_v24_dp` (`3` photo-augmented pages, `<=18c`) |
| **`real_hw_gold` — Aligned GOLD (`D-Dl_211009018`)** | `5` | `2.8%` | `D-Dl_211009018_c01` + `slub-dresden_211009018` `c01`/`c03`/`c04` clean & photo variants (`19c`) |

## Off-Manifest / Pool Quality Breakdown

- **`manifest_all_fleets_music_only.jsonl` (`35,939` pages) & `rlvr_megacorp_unlabeled_10k.tar` (`1,934` pages):** `UNLABELED_MUSIC_ONLY` (`89.1%` 3+ staves, `51.61%` landscape; visually pruned for blank pages, blank staves, dark covers, missing staves, and unsplit double spreads).
- **`D:\tmp\hw_scale_100x\archive_slub\` (`2,230` pages):** `UNLABELED_MUSIC_ONLY` (feeds `wave9`/`wave13` Noisy Student pseudolabeling).
- **`D:\tmp\rism-pdm-hw\` `D-Dl` (`6,317` pages):** `WEAK_METADATA_ONLY` (RISM PAE opening-staff incipits only; not used as full-page supervised labels).
