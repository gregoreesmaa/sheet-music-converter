# QUALITY — `alvin-se` (Alvin Portal — Swedish Cultural Heritage Consortium)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY`
- **Assessment:** Clean `CC0-1.0` Swedish archival scans with strong landscape representation (`71.6%` landscape, helping balance portrait-heavy corpora) and zero licensing friction. Music-only visual retention is `73.7%` (`2,212 / 3,003`), with the remaining `26.3%` pruned as covers, blanks, or non-music leaves.
- **Hygiene & Diversity Notes:**
  - `2,045 / 2,212` (`92.5%`) passed `prepare_pre_engraved_l8_pool.py` hygiene, SHA-256/dHash dedup, `Global EvalBlocklist`, and `Vault-60` zero-overlap checks (`112` unique works, max `137` pages/work).
  - Era profile is heavily `19c` (`71.6%`) with modest `20c_21c` (`4.5%`) and low `unknown` (`2.9%`, passing the `<= 5%` gate).
  - All `2,212` music-only rows were also included in `megacorp_archival_prints_music_only.jsonl` (mixed archival manuscripts + historical Swedish music items); `8` pure-HW pages were packed into `rlvr_megacorp_unlabeled_10k.tar`.
- **Label Status:**
  - `0` GOLD verified pages, `0` pseudo-labeled pages in `uni_fullpage_v3_140m_v5.jsonl`.
  - `2,045` hygiene-verified unlabeled music pages ready for dual-teacher pseudo-labeling or RLVR.
