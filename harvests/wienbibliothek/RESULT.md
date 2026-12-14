# Result — Wienbibliothek im Rathaus (`A-Wst`)

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured Funnel

| Stage | Works / Records | Pages / Rows | Notes |
|---|---:|---:|---|
| Mega-Corpus `fleet_05_wien_us` downloaded | — | 15,488 | 100% `PDM-1.0` (`19c`: 13,023 · `20c_21c`: 1,797 · `<=18c`: 179 · `unk`: 489) |
| Mega-Corpus `fleet_05_wien_us` music-only pruned | — | 14,314 | `92.42%` survival (`19c`: 12,055 · `20c_21c`: 1,668 · `<=18c`: 171 · `unk`: 420); +309 archival prints |
| GOLD Wave 1 (`imslp_sbb_wien_gold1`, *Winterreise*) | 1 | 68 | `38` stage-2 3-staff pages -> **`18` `real_hw_gold` pages** promoted into `v5` |
| GOLD Wave 2 OAI-PMH `set=Musik` scanned | 1,525 | — | Cached in `D:\tmp\wien_gold_w2\oai_musik_cache.jsonl` |
| GOLD Wave 2 paired with digital scores (`wien_gold_w2`) | 22 | 269 | `13` Schubert, `5` Brahms, `4` Hugo Wolf (`1` eval-blocked); `269` IIIF canvases downloaded (`0` failed) + `269` `jobs.jsonl` |
| **Active in `uni_fullpage_v3_140m_v5.jsonl`** | — | **20** | `20` clean, `0` photo (`18` `real_hw_gold` [`19c`] + `2` `real_hw_pseudo` [`20c_21c`]) |

## Remaining Potential / Blockers
- **`wien_gold_w2` (`269` paired canvases across `22` works)** is fully downloaded and staged locally (`D:\tmp\wien_gold_w2\jobs.jsonl`), awaiting a Kaggle `2×T4` or Local 4080S forced-alignment pass (`scripts/align_cached_hw_symbolic.py`).
- **`14,314` music-only pages** (including `1,668` `20c_21c` pages) remain untapped in `mega_corpus_200gb/unlabeled_hw/manifest_all_fleets_music_only.jsonl`.
