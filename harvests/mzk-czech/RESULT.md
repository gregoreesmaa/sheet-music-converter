# RESULT — `mzk-czech` (Moravian Library Brno — MZK Kramerius v7)

- **Outcome Enum:** `DOWNLOADED_UNLABELED`
- **Summary Verdict:** High-purity Czech/Moravian music manuscript harvest (`5,138` raw pages, `4,820` music-only [`93.8%`], `4,643` JPEGs / `3.385 GB` live on disk across `120` works, `4,624` hygiene-clean in `EXP-L8`) with strong modern-era balance (`81.4%` `19c–21c`, `0%` unknown era) and `100%` `PDM-1.0` legal chain. Currently **completely untapped for supervised training (`0` rows in `uni_fullpage_v3_140m_v5.jsonl`, `0` GOLD rows, `0` RLVR-10k rows)** — high-value ready pool for dual-teacher pseudo-labeling, RLVR, or GOLD alignment.

## Final Measured Counts

| Metric | Count | Notes |
|---|---:|---|
| `HWFleet-09` harvested pages | `5,138` (`120` works) | `3.705 GB` raw manifest bytes (`manifest_fleet_09.jsonl`) |
| Music-only filtered pages | `4,820` (`120` works) | `93.8%` retention (`manifest_all_fleets_music_only.jsonl`) |
| Live JPEGs on disk | `4,643` (`3.385 GB`) | `4,637` of `4,820` music-only rows present in `fleet_09_central_eu/mzk_czech_hw/` |
| Clean `EXP-L8` pool pages | `4,624` (`116` works) | `19.73%` share of `23,436`-page `exp_l8_pre_engraved_house_balanced.jsonl` |
| Packed in `rlvr_megacorp_unlabeled_10k.tar` | `0` pages | Misrouted to `archival_prints` because `fleet_09` omitted from `PURE_HW_FLEET_HINTS` |
| Included in `uni_fullpage_v3_140m_v5.jsonl` | `0` rows | Verified `0` true `mzk_czech_hw` rows (distinct from Polish `PL-KOZmzk`) |
| GOLD verified (`gold_v2`–`v4`) | `0` rows | Untapped for GOLD digital-twin alignment |

## Era & Layout Breakdown (`manifest_fleet_09.jsonl`, `5,138` pages)

- **Era:** `19c`: `2,513` (`48.91%`), `20c_21c`: `1,671` (`32.52%`), `<=18c`: `954` (`18.57%`), `unknown`: `0` (`0.00%`).
- **Orientation:** `3,691` portrait (`71.84%`), `1,447` landscape (`28.16%`).
- **Top Composers:** Unattributed (`286`), Otto Zweig (`244`), Pavel Vranický (`184`), W. A. Mozart (`170`), Alfréd Mahovský (`140`), František Kramář (`140`), Antonio Salieri (`140`), Antonín Emil Titl (`140`), Wenzel Müller (`140`), Joseph Haydn (`140`).
