# POINTERS — `polona-pl`

## Repo Scripts & Tests
- `scripts/harvest_rism_polona_gold.py` — Offline Polona paired join harvester (`4,874` on-disk pages → `polona_paired_gold/jobs.jsonl`) + RISM bulk MARCXML crosswalk.
- `scripts/test_harvest_rism_polona_gold.py` — Unit tests for Polona/RISM paired join and PD guardrails.
- `tmp-train/mvd/harvest_polona_rism.py` — Commercial-safe `PL-Wn` RISM Online PAE incipit + Polona IIIF harvester.
- `tmp-train/mvd/test_harvest_20c_modernist.py`, `tmp-train/mvd/test_harvest_20c_stage_salon_pedagogy.py`, `tmp-train/mvd/test_harvest_archives_pd_50k.py` — URL allowlist, TDM opt-out, and work-spread tests.
- `docs/DATA_PROVENANCE_AND_LEGALITY.md` (§3.1, line 42) — Allowlist entry for Polona / Biblioteka Narodowa (`PL-Wn`).

## Local Disk Artifacts (`D:\tmp`, outside git)
- `D:\tmp\hw-corpus-50k\archives_pd\images\polona_pl\` (`533` pages)
- `D:\tmp\hw-corpus-20c21c\early20c_modernist\images\polona_pl\` (`1,081` pages)
- `D:\tmp\hw-corpus-20c21c\folk_choral_jazz\images\` (`2,266` `polona*` pages)
- `D:\tmp\hw-corpus-20c21c\stage_salon_pedagogy\images\` (`994` `polona*` pages)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_09_central_eu\polona_pl\` (`6,566` pages across `1,134` non-empty works)
- `D:\tmp\pdm-bach-chopin-hw\` (`18` Polona Chopin works / `136` pages + `summary.json`)
- `D:\tmp\rism-pdm-hw-extra\` (`66` RISM `PL-Wn` pairs + `summary.json`)
- `D:\tmp\polona_paired_gold\` (`jobs.jsonl`: `82` matched works / `512` pages + `summary.json`)
- `D:\tmp\symbolic_hw_gold_polona_snap2220\` (`polona_rism_snapshot_2220_verified_65_35.jsonl`: `23` verified pages, `120` bekern files, QA sheets)
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`67` active Polona real-scan rows; `68` in `D:\tmp\uni_fullpage_iter29.jsonl`)
