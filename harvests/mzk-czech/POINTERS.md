# POINTERS — `mzk-czech` (Moravian Library Brno — MZK Kramerius v7)

## Upstream Endpoints
- **Portal / Kramerius v7:** `https://www.digitalniknihovna.cz/mzk/view/<uuid>`
- **Query Filter:** `accessibility:public`, `licenses:['public']`, `genres.facet:'Hudební rukopisy'`

## On-Disk Data & Manifests (`D:\tmp`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_09_central_eu\mzk_czech_hw\` — `4,643` live JPEGs across `120` work subdirectories (`3.385 GB`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_fleet_09.jsonl` — `5,138` `mzk_czech_hw` rows (`120` works, `3.705 GB` raw)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_09_central_eu\summary_fleet_09.json` — `HWFleet-09` aggregate summary (`mzk_czech_hw`: `5,138`)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\ATTRIBUTION_fleet_09.md` — legal & ToS audit notice for `mzk_czech_hw`
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` — `4,820` music-only rows (`120` works)
- `D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl` — `4,820` rows (routed here because `fleet_09` omitted from `PURE_HW_FLEET_HINTS`)
- `D:\tmp\exp_l8_pre_engraved_house_balanced.jsonl` + `_summary.json` — `4,624` hygiene-clean rows (`116` works, `19.73%` of L8 pool)

## Repo Scripts & Docs
- `tmp-train/mvd/prepare_pre_engraved_l8_pool.py` — house-balanced L8 pool builder preserving 100% of clean `mzk_czech_hw`
- `tmp-train/mvd/test_prepare_pre_engraved_l8_pool.py` — unit test covering `mzk_czech_hw`
- `D:\tmp\mega_corpus_200gb\prune_megacorp_music_only.py` — music-only visual filter & pure-HW router
