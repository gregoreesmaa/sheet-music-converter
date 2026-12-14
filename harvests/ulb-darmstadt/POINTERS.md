# POINTERS — `ulb-darmstadt` (ULB Darmstadt — *TUdigit*, `D-DS`)

## Upstream Endpoints
- **IIIF v2 Manifest:** `https://tudigit.ulb.tu-darmstadt.de/show/<Mus-Ms-id>/manifest.json`
- **Image Download:** `https://tudigit.ulb.tu-darmstadt.de/image/<Mus-Ms-id>/4/<page>.jpg`
- **OAI-PMH:** `https://tudigit.ulb.tu-darmstadt.de/oai` (`set=musikhandschriften`)

## On-Disk Data & Manifests (`D:\tmp`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_de_leipzig_darmstadt\manifest_fleet_05_de.jsonl` — `4,620` `ulb_darmstadt` rows (`186` works, `3.069 GB` raw)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_de_leipzig_darmstadt\summary_fleet_05_de.json` — `HWFleet-05` final summary JSON (`2.8578 / 2.858 GB`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_de_leipzig_darmstadt\ATTRIBUTION_fleet_05_de.md` — legal/attribution record (aggregated in `ATTRIBUTION_ALL_FLEETS.md`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_de_leipzig_darmstadt\ulb_darmstadt\` — `213` JPEGs remaining on disk (`0.107 GB`) across `186` work subdirs
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` — `4,542` music-only rows (`98.31%` retention)
- `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar` + `.jsonl` — `345` packed RLVR pages (`101` works)
- `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` — `20` pre-engraved rows (`2` works; out of `22` in `megacorp_archival_prints_music_only.jsonl`)
- `D:\tmp\wave11_matched_hw_gold_queue.jsonl` — `10` matched GOLD queue rows (`<=18c`, `Mus-Ms-1323`)
- `D:\tmp\gold_harvest_wave10\wave10_hough_hits.jsonl` — `3` Hough hits (`2` Weber works; `1` in `wave10_hough_for_promote.jsonl`)
- `D:\tmp\real-hw-pseudolabels-v4-wave10\manifest_wave10_pruned.jsonl` — `27` pruned rows (`19c`)
- `D:\tmp\real-hw-pseudolabels-v4-wave13\manifest_wave13_pruned.jsonl` — `22` pruned rows (`21` `19c`, `1` `20c_21c`)
- `D:\tmp\real-hw-pseudolabels-v4-wave15b\manifest_wave15b_pruned.jsonl` — `55` pruned rows (`56` raw, `19c`)
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` — `14` supervised rows (`9` Wave 13 + `5` Wave 10)
- `D:\tmp\uni_fullpage_iter29.jsonl` — `63` supervised rows (`39` Wave 15b + `19` Wave 13 + `5` Wave 10)

## Repo Scripts & Docs
- `scripts/build_wave14_consensus_input.py` — lists `fleet_05_de_leipzig_darmstadt`
- `tmp-train/mvd/prepare_pre_engraved_l8_pool.py` — `_SOURCE_REPO_ALIASES` entry `("ulb darmstadt", "ulb_darmstadt")`
- `experiments/2026-12-05T00-00-ns-v4-wave10-megacorp-gold-t4/OUTCOME.md` — Wave 10 (`27` ULB Darmstadt rows)
- `experiments/2026-12-05T13-30-ns-v4-wave13-pure-hw-19c21c-t4/OUTCOME.md` — Wave 13 (`22` ULB Darmstadt rows, `9/9` eyeball QA PASS)
- `experiments/2026-12-06T14-00-ns-v4-wave15b-pure-hw-expl5c-t4/OUTCOME.md` — Wave 15b (`55` ULB Darmstadt rows)
