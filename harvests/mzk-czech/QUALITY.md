# QUALITY — `mzk-czech` (Moravian Library Brno — MZK Kramerius v7)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY`
- **Assessment:** Exceptionally clean archival music-manuscript harvest (`93.8%` music-only pass rate: `4,820 / 5,138`), zero unknown-era rows (`0 / 5,138`), strong `19c–21c` share (`81.4%`), and rich Czech/Austro-Hungarian handwriting diversity (Moravian composers + Classical/Romantic repertoire).
- **Hygiene & Routing Notes:**
  - `4,624 / 4,820` (`95.9%`) passed `prepare_pre_engraved_l8_pool.py` hygiene, SHA-256/dHash dedup, `Global EvalBlocklist`, and `Vault-60` zero-overlap filtering (`116` unique works, max `139` pages/work).
  - **Known Pipeline Quirk:** `prune_megacorp_music_only.py` omitted `fleet_09_central_eu` from `PURE_HW_FLEET_HINTS`, routing all `4,820` MZK handwritten manuscript pages into `megacorp_archival_prints_music_only.jsonl` instead of the pure-HW RLVR pool (`rlvr_megacorp_unlabeled_10k.tar`). Because MZK was queried specifically with `genres.facet:'Hudební rukopisy'` (music manuscripts), these pages are genuine handwritten manuscripts (with minor mixed archival material) and should be treated as prime real-HW candidates.
  - **Disambiguation Warning:** Do not confuse `mzk_czech_hw` (Moravian Library Brno, `CZ-Bm`) with Polish RISM siglum `PL-KOZmzk` (which appears in Polona/NIFC gold logs).
- **Label Status:**
  - `0` GOLD verified pages, `0` pseudo-labeled pages in `uni_fullpage_v3_140m_v5.jsonl`.
  - `4,624` hygiene-verified unlabeled music pages ready for dual-teacher pseudo-labeling or RLVR.
