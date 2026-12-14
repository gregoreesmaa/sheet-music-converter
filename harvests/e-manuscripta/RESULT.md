# RESULT — `e-manuscripta` (Swiss Archival Consortium)

- **Outcome Enum:** `EXHAUSTED`
- **Summary Verdict:** OAI-PMH `set=noten` (`1,979` cached records) was fully swept by `HWFleet-05`, yielding `5,967` raw pages (`457` works, `3.43 GB`) and `4,590` music-only pages (`417` works), before the fleet was reassigned to higher-yield archives (`fleet_05_wien_us`, `fleet_05_de_leipzig_darmstadt`). Because `e-manuscripta` `set=noten` suffers from heavy correspondence/prose contamination (e.g., Wagner letters), `e_manuscripta` is hard-banned by default in `tmp-train/mvd/harvest_real_hw_pseudolabels.py` (`_HARD_BANNED_ARCHIVES`), and `20c_21c` share is only `2.72%`. No further scraping of `e-manuscripta.ch` is warranted.

## Final Measured Counts

| Metric | Count | Notes |
|---|---:|---|
| OAI-PMH `set=noten` cache | `1,979` records | `D:\tmp\mega_corpus_200gb\tmp\emanuscripta_oai_cache.jsonl` |
| `HWFleet-05` harvested pages | `5,967` (`457` works) | `3.428 GB` summary (`3.680 GB` raw manifest bytes) |
| Music-only filtered pages | `4,590` (`417` works) | `76.9%` retention in `manifest_all_fleets_music_only.jsonl` |
| Remaining on disk (`fleet_05_emanuscripta`) | `138` JPEGs (`0.078 GB`) | `131` in music-only manifest; bulk pruned post-packing |
| Remaining on disk (`unlabeled-10k-real/intl_hw`) | `450` JPEGs (`0.189 GB`) | `126` works (earlier curated Swiss HW batch) |
| Remaining on disk (`hw-corpus-50k`) | `15` JPEGs (`0.004 GB`) | Legacy `archives_pd` sample |
| Packed in `rlvr_megacorp_unlabeled_10k.tar` | `228` pages | `142` `<=18c`, `86` `19c` |
| Included in `exp_l8_pre_engraved_house_balanced` | `12` pages (`2` works) | Out of `21` in `megacorp_archival_prints_music_only.jsonl` |
| Included in `uni_fullpage_v3_140m_v5.jsonl` | `1` row | `wave13_pure_hw_t4` single-teacher pseudo-label (`19c`) |
| GOLD verified (`gold_v2`–`v4`) | `0` rows | `rism-pdm-hw-intl` (`300` incipits) quarantined (`§3.2`) |

## Era & Layout Breakdown (`HWFleet-05`, `5,967` pages)

- **Era:** `19c`: `3,421` (`57.79%` known), `<=18c`: `2,338` (`39.49%`), `20c_21c`: `161` (`2.72%`), `unknown`: `47` (`0.79%`).
- **Orientation:** `4,830` portrait (`80.95%`), `1,137` landscape (`19.05%`).
- **Staff Buckets:** `1–2` staves: `2,760` (`46.25%`), `3–4` staves: `434` (`7.27%`), `5+` staves: `2,773` (`46.47%`; `53.75%` multi-staff `3+`).
