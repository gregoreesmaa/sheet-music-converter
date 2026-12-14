# Progress — `slub-dresden`

## Chronological Pipeline Log

1. **2026-11-23..24 — Initial RISM `D-Dl` Route A Harvest (`harvest_rism_pdm.py`):**
   - Downloaded `6,317` `D-Dl` `PDM-1.0` manuscript pages into `D:\tmp\rism-pdm-hw\`.
2. **2026-12-01..03 — Targeted `archive_slub` & Bach GOLD Promotion (`harvest_slub_pdm.py`, `promote_slub_bach_gold.py`, `harvest_gold_v2.py`):**
   - `D:\tmp\hw_scale_100x\archive_slub\`: scanned `3,551` RISM records (`2,148` pre-dedup -> `1,403` queued unique works -> `1,152` attempted -> `308` unique works fetched) -> downloaded `2,230` `PDM-1.0` pages (`540.72 MB`).
   - Built `tmp-train/mvd/promote_slub_bach_gold.py` to strip the grey SLUB digital-library footer bar, convert staff-1 G2 -> authentic 18c C1 soprano clef, and verify 0 OOV / 0 eval leakage. Promoted `3` eyeball-verified Bach WTC near-gold pages (`near_gold_eyeball_asis:bach_slub_v24_dp`) plus `slub-dresden_211009018` GOLD pages (`hw_gold_harvest_v2`).
3. **2026-12-04 — Mega-Corpus `HWFleet-02` (`fleet_02_slub`):**
   - Reached full `22.0 / 22.0 GB` quota (`39,187` `PDM-1.0` pages across `1,650` unique works; `51.61%` landscape; `89.1%` 3+ staves; `6.77 MB/s`, `693 pages/min`).
   - Variance gate snapshot (`variance_fleet_02.json`): passed `6/7` gates (`<=18c = 33.0%`, `19c = 47.17%`, `unknown = 3.26%`, `landscape = 51.61%`, `3+ staves = 89.1%`, `commercial = 100%`), missed `20c_21c >= 35%` (`19.83%`).
4. **2026-12-04..05 — Music-Only Pruning & RLVR Packing (`prune_megacorp_music_only.py`, `repack_rlvr_10k.py`):**
   - Visual music-only pruning retained `35,939 / 39,187` (`91.7%`) SLUB pages in `manifest_all_fleets_music_only.jsonl` (`3,248` pruned).
   - Packed `1,934` SLUB pages into `D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar` (2nd largest archive in RLVR 10k).
   - Following downstream packing/pruning, `807` `.jpg` files remain loose on disk in `fleet_02_slub\` (plus `127` `.jpg` in `unlabeled_hw\rism_slub\`).
5. **2026-12-05..08 — Noisy Student Pseudolabeling & Manifest Integration:**
   - Promoted into `uni_fullpage_iter29.jsonl` (`330` rows: `325` pseudo, `5` gold) and `uni_fullpage_v3_140m_v5.jsonl` (`178` rows: `170` pseudo, `8` gold).

## Key Bottlenecks

- **20c–21c Era Deficit:** SLUB's digitized PDM catalog is predominantly 18c–19c (`80.17%` of known-era `fleet_02_slub` pages vs `19.83%` `20c_21c`), tripping the `era_20c21c_ge_35` gate in `variance_fleet_02.json` and capping raw SLUB share in `v5` training.
- **SLUB Footer Watermark & Historical Clefs:** Digitized SLUB pages include a grey bottom watermark bar and 18c C1 soprano clefs, requiring explicit preprocessing (`crop_slub_footer`, `convert_staff1_to_soprano_c1`) for GOLD alignment.

## Experiment & Transcript References

- **Experiments:** `experiments/2026-12-03T19-00-ns-v4-wave7-gold-l2b600-t4/`, `experiments/2026-12-05T00-00-ns-v4-wave10-megacorp-gold-t4/`, `experiments/2026-12-01T08-10-exp-d1-multicanvas-iiif-gold/`.
- **Transcripts:** `dd842155-8931-4f97-9016-33cda7cc365a`, `0b1d164b-4636-4df0-87f3-ee3807ce2f60`, `31bd850a-5d36-4ea2-9494-6ec332d82eb3`, `a87e19e4-60c2-412b-957a-88eff23281dc`.
