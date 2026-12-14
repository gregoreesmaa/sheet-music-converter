# Quality — `rism-online`

**Quality Enum:** `PSEUDO_SINGLE_TEACHER`

## Active Training Manifest (`uni_fullpage_v3_140m_v5.jsonl`) Breakdown (`88` rows)

| Quality Tier / Source | Count | Share | Notes |
|---|---:|---:|---|
| **`real_hw_pseudo` — Single-Teacher Noisy Student** | `80` | `90.9%` | `wave13_pure_hw_t4` (`43`), `wave11_gold_t4` (`14`), `wave10_megacorp_t4` (`13`), `wave6_t4` (`8`), `wave8_multistaff_t4` (`2`) |
| **`real_hw_pseudo` — Dual-Teacher Consensus** | `2` | `2.3%` | `wave14a_dual_teacher_consensus_iter25_4k_expl5b_200` (`2`) |
| **`real_hw_gold` — Aligned / Verified GOLD** | `6` | `6.8%` | `D-Dl_211009018_c01`, `D-B_1001164401_c01`, `PL-Wn_300041226_c01`, `rism_bsb/450100814/p0007`, `rism_pdm_openscore` Schumann & Cornelius (`D-B`) |

## Off-Manifest / Pool Quality Breakdown

- **`D:\tmp\rism-pdm-hw\` (`11,125` pages) & `rism-pdm-hw-extra` (`66` pages):** `WEAK_METADATA_ONLY` (Plaine & Easie opening-staff incipits converted at `99.01%` rate, `6,415/6,479`, NEVER used as full-page supervised labels).
- **`D:\tmp\rism-pseudolabels-ov39\` (`792` kept / `1,200` scored):** `PSEUDO_SINGLE_TEACHER` (`iter13` EMA checkpoint; `721` high-rhythm `beat_valid >= 0.85`, `71` standard `beat_valid >= 0.70`, `eos_rate_kept = 0.9646`; `408` rejected: `206` loop, `203` low beat-valid, `42` low parse, `25` too short, `5` low logprob).
- **Mega-corpus RISM fleets (`61,578` music-only kept in `manifest_all_fleets_music_only.jsonl`):** `UNLABELED_MUSIC_ONLY` (visually pruned for blanks, blank staves, dark covers, missing staff lines, and unsplit double spreads).
- **Quarantined (`rism-pdm-hw-intl`, `300`–`497` opening-staff incipits):** Hard-blocked in `audit_hw_variance.py` (not full-page aligned).
