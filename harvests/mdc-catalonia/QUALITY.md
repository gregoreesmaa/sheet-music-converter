# QUALITY — `mdc-catalonia` (Memòria Digital de Catalunya — MDC CSUC)

- **Quality Enum:** `PSEUDO_DUAL_TEACHER`
- **Assessment:** High-resolution CONTENTdm IIIF v2 archival scans (`2000 px` wide standard fetch) with strong music-page purity (`87.54%` retention after music-only filtering: `44,922 / 51,318`) and rich `20c_21c` multi-staff orchestration (`73.36%` `3+` staves, `68.18%` `5+` staves).
- **Filtering & Label-Tier Findings:**
  - **Dual-Teacher Consensus (`Wave 14a`, highest active tier):** `779`–`780` `20c_21c` pages were scored by two independent teachers (`iter25_s2_4k` + `exp_l5b_200`); `34` pages (`4.4%` strict consensus pass rate, `26` unique works) achieved cross-teacher agreement and were promoted into both `uni_fullpage_v3_140m_v5.jsonl` and `uni_fullpage_iter29.jsonl`.
  - **Single-Teacher Noisy Student:** `3` additional rows in `v3_140m_v5` (`2` Wave 10, `1` Wave 13) and `5` in `iter29` (+`2` Wave 15b).
  - **Pre-Engraved Split:** `139` archival printed pages (`5` works, e.g. `mdc_felippedrell_23069`) were cleanly separated into `megacorp_archival_prints_music_only.jsonl` (`132` kept in `exp_l8_pre_engraved_house_balanced.jsonl`).
  - **GOLD Alignment Gap:** `0` final GOLD verified rows (`1` pre-QA match in `gold_harvest_v2` did not survive final eyeball QA) because Catalan/Spanish repertoire (Morera, Pedrell, Forns i Sabater) has minimal overlap with standard digital MusicXML corpora (`PDMX`/`OpenScore`).
  - **Eval Isolation:** `0` entries in `vault60_blocklist.json`; `0` overlap with `NorthStar v0.3` / `suite31_hw` / `gate20`.
