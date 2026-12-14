# QUALITY — `ulb-darmstadt` (ULB Darmstadt — *TUdigit*, `D-DS`)

- **Quality Enum:** `PSEUDO_SINGLE_TEACHER`
- **Assessment:** Exceptionally clean TUdigit IIIF v2 archival scans (`tudigit.ulb.tu-darmstadt.de`) with the **highest music-only purity (`98.31%`: `4,542 / 4,620`)** and **highest multi-staff density (`93.66%` `3+` staves, `87.10%` `5+` staves)** among the regional German fleets, plus near-even portrait/landscape balance (`53.2%` / `46.8%`).
- **Filtering & Label-Tier Findings:**
  - **Single-Teacher Noisy Student (active supervised tier):** `63` rows in `uni_fullpage_iter29.jsonl` (`39` Wave 15b, `19` Wave 13, `5` Wave 10) and `14` rows in `uni_fullpage_v3_140m_v5.jsonl` (`9` Wave 13, `5` Wave 10) — `100%` `19c`, `CC0-1.0`. Wave 13 visual eyeball QA passed **`9/9` — 100% genuine handwritten manuscripts, 0 prints**.
  - **Dual-Teacher Consensus (`Wave 14a`):** `0` rows (Wave 14a targeted `20c_21c` works, whereas ULB Darmstadt is `97.1%` `<=18c` + `19c`).
  - **Pre-Engraved Split:** Only `22` archival printed pages (`2` works: `Mus-Ms-1390`, `Mus-Ms-1522`) were routed to `megacorp_archival_prints_music_only.jsonl` (`20` kept in `exp_l8_pre_engraved_house_balanced.jsonl`).
  - **GOLD Alignment Candidates:** Strong canonical composer metadata (Bach `Mus-Ms-1323`, Weber `Mus-Ms-1377-*`, Berlioz `Mus-Ms-1392`, Beethoven, Telemann, Mozart) yielded `10` Wave 11 matched GOLD queue rows and `3` Wave 10 Hough hits (`1` for promote), though `0` have completed final GOLD full-page eyeball promotion to date.
  - **Eval Isolation:** `0` entries in `vault60_blocklist.json`; `0` overlap with `NorthStar v0.3` / `suite31_hw` / `gate20`.
