# POINTERS — `mdc-catalonia` (Memòria Digital de Catalunya — MDC CSUC)

## Upstream Endpoints
- **Portal:** `https://mdc.csuc.cat/digital/collection/<collection>/id/<id>`
- **IIIF v2 (CONTENTdm):** `https://cdm21058.contentdm.oclc.org/iiif/2/<collection>:<id>/full/2000,/0/default.jpg`
- **Discovery API:** Europeana Open API (`reusability=open`, provider `Digital Memory of Catalonia`)

## On-Disk Data & Manifests (`D:\tmp`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_10_anglo_med\manifest_fleet_10.jsonl` — `51,318` `mdc_catalonia` rows (`2,627` works, `27.047 GB` raw)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_10_anglo_med\stats_fleet_10.json` — `HWFleet-10` summary & rejection counts
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_10_anglo_med\ATTRIBUTION_fleet_10.md` — legal/attribution record (aggregated in `ATTRIBUTION_ALL_FLEETS.md`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_10_anglo_med\mdc_catalonia\` — `1,406` JPEGs remaining on disk (`0.776 GB`) across `2,627` work subdirs
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` — `44,922` music-only rows (`2,544` works)
- `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar` + `.jsonl` — `2,897` packed RLVR pages (`809` works)
- `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` — `132` pre-engraved rows (`3` works; out of `139` in `megacorp_archival_prints_music_only.jsonl`)
- `D:\tmp\real-hw-pseudolabels-v4-wave14a\manifest_wave14a_consensus_local.jsonl` — `34` dual-teacher consensus rows (`26` works, `20c_21c`)
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` — `37` supervised rows (`34` Wave 14a + `2` Wave 10 + `1` Wave 13)
- `D:\tmp\uni_fullpage_iter29.jsonl` — `39` supervised rows (+`2` Wave 15b)

## Repo Scripts & Docs
- `scripts/build_wave14_consensus_input.py` — includes `fleet_10_anglo_med` for Wave 14a dual-teacher consensus
- `tmp-train/mvd/prepare_pre_engraved_l8_pool.py` — `_SOURCE_REPO_ALIASES` entry `("catalonia", "mdc_catalonia")`
- `docs/DATA_PROVENANCE_AND_LEGALITY.md` — commercial-clean legal posture & 14-field chain-of-custody standard
