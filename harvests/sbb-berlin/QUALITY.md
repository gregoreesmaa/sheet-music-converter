# Quality — `sbb-berlin`

**Quality Enum:** `PSEUDO_SINGLE_TEACHER`

## Active Training Manifest (`uni_fullpage_v3_140m_v5.jsonl`) Breakdown (`44` rows)

| Quality Tier / Source | Count | Share | Notes |
|---|---:|---:|---|
| **`real_hw_pseudo` — Single-Teacher Noisy Student** | `23` | `52.3%` | `wave13_pure_hw_t4` (`17`), `wave10_megacorp_t4` (`4`), `wave11_gold_t4` (`2`) |
| **`real_hw_pseudo` — Dual-Teacher Consensus** | `4` | `9.1%` | `wave14a_dual_teacher_consensus_iter25_4k_expl5b_200` (`4`) |
| **`real_hw_gold` — Aligned / Verified GOLD** | `17` | `38.6%` | `1` `wave_imslp_sbb_wien_gold1_sbb` (`SBB_PPN833525425_c008.jpg`, `19c`) + `16` `D-B` GOLD pages from `pdm-openscore-hw`, `rism-pdm-hw`, and `archive_bsb_sbb` (Schumann `was-weinst-du-blumlein-d-b` / `o-lust-o-lust-d-b`, Cornelius `auftrag-d-b` / `trost-d-b`, Mendelssohn `op. 44 no. 1 d-b`, `D-B_1001164401_c01`, `sbb_464000041_c023`) |

## Off-Manifest / Pool Quality Breakdown

- **`manifest_all_fleets_music_only.jsonl` (`6,711` pages) & `rlvr_megacorp_unlabeled_10k.tar` (`551` pages):** `UNLABELED_MUSIC_ONLY` (`100% 20c_21c`, `76.3%` 3+ staves; `44` pages also categorized in `megacorp_archival_prints_music_only.jsonl`).
- **`D:\tmp\hw_scale_100x\archive_bsb_sbb\` (`308` SBB pages):** `UNLABELED_MUSIC_ONLY` (plus `1` page `sbb_464000041_c023` promoted to GOLD).
- **`D:\tmp\rism-pdm-hw\` `D-B` (`2,963` pages):** `WEAK_METADATA_ONLY` (RISM PAE opening-staff incipits only; never used as full-page supervised labels).
