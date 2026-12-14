# POINTERS — `alvin-se` (Alvin Portal — Swedish Cultural Heritage Consortium)

## Upstream Endpoints
- **OAI-PMH:** `https://www.alvin-portal.org/oai/oai` (`metadataPrefix=ksamsok-rdf` / `oai_dc`, e.g., `set=55` Musik- och teaterbiblioteket)
- **Portal:** `https://www.alvin-portal.org/`

## On-Disk Data & Manifests (`D:\tmp`)
- `D:\tmp\mega_corpus_200gb\tmp\alvin_inventory.jsonl` — `3,189` discovered OAI-PMH records
- `D:\tmp\mega_corpus_200gb\tmp\probe_alvin_kb.py` & `probe_alvin_rdf.py` — Alvin OAI-PMH discovery probes
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_08_nordic\alvin_se\` — `2,115` live JPEGs across `115` work subdirectories (`1.530 GB`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_08_nordic\manifest_fleet_08.jsonl` — `3,003` `alvin_se` rows (`115` works, `1.865 GB`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_08_nordic\ATTRIBUTION_fleet_08.md` — legal & ToS audit notice for `alvin_se`
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` — `2,212` music-only rows (`115` works)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl` — `2,212` rows
- `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar` + `.jsonl` — `8` packed RLVR pages (`19c`)
- `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` + `_summary.json` — `2,045` hygiene-clean rows (`112` works, `8.73%` of L8 pool)

## Repo Scripts & Docs
- `tmp-train/mvd/prepare_pre_engraved_l8_pool.py` — house-balanced L8 pool builder preserving 100% of clean `alvin_se`
- `tmp-train/mvd/test_prepare_pre_engraved_l8_pool.py` — unit test covering `alvin_se`
- `progress.md` (L2742) — global public archive audit selecting Alvin Portal Sweden (`PDM 1.0 + CC0`)
