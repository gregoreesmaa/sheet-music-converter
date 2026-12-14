# POINTERS — `e-manuscripta` (Swiss Archival Consortium)

## Upstream Endpoints
- **Portal / IIIF v2:** `https://www.e-manuscripta.ch/i3f/v20/<obj_id>/manifest`
- **OAI-PMH:** `https://www.e-manuscripta.ch/oai` (`set=noten`)

## On-Disk Data & Manifests (`D:\tmp`)
- `D:\tmp\mega_corpus_200gb\tmp\emanuscripta_oai_cache.jsonl` — `1,979` cached OAI-PMH records
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_emanuscripta\manifest_fleet_05.jsonl` — `5,967` rows (`457` works, `3.680 GB` raw)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_emanuscripta\summary_fleet_05.json` — fleet summary JSON
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_emanuscripta\` — `138` JPEGs remaining on disk (`0.078 GB`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` — `4,590` music-only rows (`417` works)
- `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar` + `.jsonl` — `228` packed RLVR pages
- `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` — `12` pre-engraved rows (`2` works)
- `D:\tmp\unlabeled-10k-real\intl_hw\` — `450` verified Swiss HW JPEGs (`126` works, `0.189 GB`)
- `D:\tmp\hw-corpus-50k\archives_pd\images\e_manuscripta\` — `15` legacy JPEGs (`0.004 GB`)
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` — `1` supervised pseudo-label row (`fleet_05_emanuscripta\2336\p0004.jpg`)

## Repo Scripts & Docs
- `tmp-train/mvd/harvest_real_hw_20c21c_boost.py` — RISM/IIIF resolver for `e-manuscripta.ch`
- `tmp-train/mvd/harvest_rism_iiif_50k.py` — `e-manuscripta.ch` IIIF manifest builder
- `tmp-train/mvd/harvest_real_hw_pseudolabels.py` — `_HARD_BANNED_ARCHIVES` entry (`e_manuscripta`)
- `tmp-train/mvd/vault60_blocklist.json` — `5` sealed `e-manuscripta` eval/NC works
- `docs/DATA_PROVENANCE_AND_LEGALITY.md` — `§3.1` allowlist & `§3.2` `rism-pdm-hw-intl` quarantine
- `progress.md` (L2742–L2748) — early Swiss `e-manuscripta.ch` pilot ledger
