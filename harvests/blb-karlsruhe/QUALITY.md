# QUALITY — `blb-karlsruhe` (Badische Landesbibliothek Karlsruhe — `D-KA`)

- **Quality Enum:** `PSEUDO_SINGLE_TEACHER`
- **Assessment:** Clean, museum-grade `2000 px` IIIF v20 archival scans (`digital.blb-karlsruhe.de`) with strong music-only retention (`86.09%`: `15,387 / 17,874`), balanced portrait/landscape split (`54.1%` / `45.9%`), high multi-staff density (`81.20%` `3+` staves), and `0%` `<=18c` or `unknown`-era rows.
- **Filtering & Label-Tier Findings:**
  - **Single-Teacher Noisy Student (dominant supervised tier):** `235 / 237` (`99.2%`) of `iter29` rows (`148` Wave 15b, `84` Wave 13, `3` Wave 10) and `78 / 80` (`97.5%`) of `v3_140m_v5` rows (`75` Wave 13, `3` Wave 10). Visual eyeball QA on Wave 13 (`experiments/2026-12-05T13-30-ns-v4-wave13-pure-hw-19c21c-t4/OUTCOME.md`) passed **`9/9` — 100% genuine handwritten manuscripts, 0 prints**.
  - **Dual-Teacher Consensus (`Wave 14a`):** `2` additional `20c_21c` pages (`2` works, e.g. `blb_karlsruhe_3936637`) promoted into both `v3_140m_v5` and `iter29`.
  - **Pre-Engraved Split:** `131` archival printed pages (`3` works, e.g. `blb_karlsruhe_118085`) cleanly separated into `megacorp_archival_prints_music_only.jsonl` (`126` kept in `exp_l8_pre_engraved_house_balanced.jsonl`).
  - **Metadata Limitation:** `13,075 / 17,874` (`73.2%`) raw rows carry `composer=unknown` in OAI-PMH metadata, limiting metadata-driven GOLD cross-corpus matching (`0` GOLD verified rows; `69` rows / `8` works queued in `wave10_gold_priority_queue.jsonl`).
  - **Eval Isolation:** `0` entries in `vault60_blocklist.json`; `0` overlap with `NorthStar v0.3` / `suite31_hw` / `gate20`.
