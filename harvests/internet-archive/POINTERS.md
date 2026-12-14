# Pointers — Internet Archive (`internet-archive`)

## Repo Scripts & Tests
- `tmp-train/mvd/harvest_real_hw_20c21c_boost.py` — `harvest_internet_archive()` via `archive.org/advancedsearch.php` + `iiif.archive.org`.
- `tmp-train/mvd/harvest_unlabeled_10k.py` — Pre-1928 PD sheet music & IMSLP-on-IA harvester (`ia_sheetmusic_pre1928`).
- `tmp-train/mvd/harvest_20c_folk_choral_jazz.py`, `harvest_20c_modernist.py`, `harvest_20c_stage_salon_pedagogy.py`, `harvest_21c_contemporary.py` — 20c–21c IA queries & tests.
- `tmp-train/mvd/harvest_real_hw_pseudolabels.py` — `check_noisy_archive()` (`internet_archive` quarantined by default unless `--include-noisy-archives`).
- `D:\tmp\mega_corpus_200gb\tmp\run_fleet_06.py` — Exclusive `HWFleet-06` harvester (`fleet_06_status.json`).

## Local Disk Artifacts (`D:\tmp`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_06_ia\` — `5,251` JPEGs (`3,284.34 MB`) on disk.
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_fleet_06.jsonl` (`5,849` rows) & `ATTRIBUTION_fleet_06.md`.
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\internet_archive\` — `78` JPEGs from earlier 21k base harvest (`summary.json`: `1,007` rows).
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` (`5,347` IA rows) & `megacorp_archival_prints_music_only.jsonl` (`5,347` IA rows).
- `D:\tmp\hw_scale_100x\unified_real_hw_new_11k.jsonl` (`2,311` IA rows) & `D:\tmp\hw-corpus-20c21c\verified_20c21c_index.jsonl` (`153` IA rows).
- `D:\tmp\real-hw-pseudolabels-v4-wave{5,8,9,10}\manifest_wave*_pruned.jsonl` (`7`, `15`, `6`, `16` IA rows).
- `D:\tmp\uni_fullpage_iter29.jsonl` (`18` rows) & `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`18` rows).

## Experiments & Conversations
- `experiments/2026-12-02T22-50-ns-v4-wave3-t4/OUTCOME.md` & `experiments/2026-12-03T01-55-ns-v4-wave4-gold-11k-t4/README.md` — `check_noisy_archive()` quarantine & `--include-noisy-archives` fix.
- `experiments/2026-12-05T00-00-ns-v4-wave10-megacorp-gold-t4/OUTCOME.md` — `16` IA pseudo-labeled pages accepted.
- `experiments/2026-12-05T13-30-ns-v4-wave13-pure-hw-19c21c-t4/OUTCOME.md` — Explicit exclusion of `archive.org` for pure-HW wave.
- `experiments/2026-12-06T13-37-exp-l8-engraving-rlvr-100k/PLAN.md` — `5,347` IA pages earmarked for archival engraving RLVR.
- Conversations: `dd842155-8931-4f97-9016-33cda7cc365a`, `de3f0156-0f29-4f23-b579-7312738c87d4`.
