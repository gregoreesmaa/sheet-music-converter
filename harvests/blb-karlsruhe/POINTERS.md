# POINTERS — `blb-karlsruhe` (Badische Landesbibliothek Karlsruhe — `D-KA`)

## Upstream Endpoints
- **IIIF v20 Manifest:** `https://digital.blb-karlsruhe.de/i3f/v20/<id>/manifest`
- **Image Download:** `https://digital.blb-karlsruhe.de/download/webcache/2000/<page_id>`
- **OAI-PMH:** `https://digital.blb-karlsruhe.de/oai`

## On-Disk Data & Manifests (`D:\tmp`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_08_nordic\manifest_fleet_08.jsonl` — `17,874` `blb_karlsruhe` rows (`641` works, `12.073 GB` raw)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_08_nordic\ATTRIBUTION_fleet_08.md` — legal/attribution record (aggregated in `ATTRIBUTION_ALL_FLEETS.md`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_08_nordic\blb_karlsruhe\` — `561` JPEGs remaining on disk (`0.389 GB`) across `641` work subdirs
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` — `15,387` music-only rows (`641` works)
- `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar` + `.jsonl` — `883` packed RLVR pages (`338` works)
- `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` — `126` pre-engraved rows (`3` works; out of `131` in `megacorp_archival_prints_music_only.jsonl`)
- `D:\tmp\real-hw-pseudolabels-v4-wave13\manifest_wave13_pruned.jsonl` — `96` pruned pure-HW rows (`118` raw)
- `D:\tmp\real-hw-pseudolabels-v4-wave14a\manifest_wave14a_consensus_local.jsonl` — `2` dual-teacher consensus rows (`2` works, `20c_21c`)
- `D:\tmp\real-hw-pseudolabels-v4-wave15b\manifest_wave15b_pruned.jsonl` — `200` pruned pure-HW rows (`227` raw)
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` — `80` supervised rows (`75` Wave 13 + `3` Wave 10 + `2` Wave 14a)
- `D:\tmp\uni_fullpage_iter29.jsonl` — `237` supervised rows (`148` Wave 15b + `84` Wave 13 + `3` Wave 10 + `2` Wave 14a)

## Repo Scripts & Docs
- `scripts/harvest_mega_unlabeled_hw.py` — BLB Karlsruhe IIIF v20 resolver & ToS audit metadata
- `tmp-train/mvd/harvest_real_hw_20c21c_boost.py` — `rism:blb_karlsruhe` IIIF v20 manifest builder
- `tmp-train/mvd/prepare_pre_engraved_l8_pool.py` — `_SOURCE_REPO_ALIASES` entry `("karlsruhe", "blb_karlsruhe")`
- `experiments/2026-12-05T13-30-ns-v4-wave13-pure-hw-19c21c-t4/OUTCOME.md` — Wave 13 (`118` BLB rows, `9/9` eyeball QA PASS)
- `experiments/2026-12-06T14-00-ns-v4-wave15b-pure-hw-expl5c-t4/OUTCOME.md` — Wave 15b (`200` BLB rows, #1 archive)
