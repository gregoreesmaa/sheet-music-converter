# Progress — `rism-online`

## Chronological Pipeline Log

1. **2026-11-23..24 — Route A PDM + PAE Discovery & Download (`harvest_rism_pdm.py`, `harvest_polona_rism.py`, `harvest_intl_labeled_hw.py`):**
   - Inspected `8,522` RISM sources across German allowlisted IIIF hosts -> downloaded `11,125` verified `PDM-1.0` pages into `D:\tmp\rism-pdm-hw\` (`D-Dl`: `6,317`, `D-B`: `2,963`, `D-Mbs`: `1,845`; `6,415/6,479` = `99.01%` PAE conversion).
   - Extended to `PL-Wn` (Polona) via `rism-pdm-hw-extra` (`70` inspected -> `66` verified pages) and Swiss `CH-*` (`e-manuscripta.ch`, `300` opening-staff incipits in `rism-pdm-hw-intl`, later quarantined from full-page training).
   - Consolidated `5,300` DE+CH RISM pages into `D:\tmp\unlabeled-10k-real\rism_hw` (`5,707` total discovered).
2. **2026-11-26..27 — SSL Pretraining & `OV-39` Pseudolabeling (`pretrain_ijepa_rism_v2.py`, `train_cut_rism.py`, `generate_rism_pseudolabels.py`):**
   - Ran `V-JEPA 2.1` / `LeJEPA` / `CUT` / `RLVR` ablations on unlabeled RISM pages (`experiments/2026-11-26T*rism*`).
   - Scored `1,200` pages from `D:\tmp\unlabeled-10k-real\rism_hw` with `iter13` EMA checkpoint -> kept `792` (`66.0%` yield: `721` high-rhythm, `71` standard; `408` rejected for loops/low beat-validity/shortness) in `D:\tmp\rism-pseudolabels-ov39\`.
3. **2026-12-01..07 — Multi-Canvas GOLD Matching & Slicing (`match_rism_20k_gold.py`, `fetch_gold_multicanvas.py`, `harvest_gold_v2.py`, `rism_bulk_gold`):**
   - `rism-20k-gold-v25`: scanned `1,052` RISM works (`71` with composer+catalog -> `28` matched works -> `130` candidate rows) -> `0` accepted after model-free slicing (`122` `rej_staff_mismatch`, `18` `rej_verovio`).
   - `rism-gold-multicanvas`: fetched `371` canvases across `48` matched works (`323` newly downloaded + `48` reused).
   - `hw_gold_harvest_v2`: promoted `10` verified GOLD pages (`9` `rism_gold_harvest_v2`, `1` `slub-dresden`).
   - `rism_bulk_gold` (2026-12-07): attempted `45` candidates -> `3` cached works (`19` canvases: `2` `D-Dl`, `1` `CH-E`).
4. **2026-12-03..08 — Mega-Corpus RISM-Indexed Fleets & Noisy Student Waves (`wave6`, `wave8`, `wave10`, `wave11`, `wave13`, `wave14a`, `wave15`):**
   - RISM-sourced mega-corpus fleets (`rism_slub`, `rism_onb`, `rism_sbb`) accumulated `68,368` raw pages (`61,578` kept music-only in `manifest_all_fleets_music_only.jsonl`), plus `rism_bsb` (`6,898` in initial `unlabeled_hw/summary.json`).
   - Filtered and promoted into active `uni_fullpage_iter29.jsonl` (`141` rows) and `uni_fullpage_v3_140m_v5.jsonl` (`88` rows).

## Key Bottlenecks

- **IIIF URL & License Attrition:** In `rism-pdm-hw`, `1,445` of `8,522` inspected sources lacked an allowlisted IIIF URL and `596` failed license checks (`464` rejected license token, `131` missing license metadata).
- **Automated GOLD Slicing Yield:** `rism-20k-gold-v25` yielded `0/130` accepted pages due to staff-count mismatch (`122`) and Verovio errors (`18`) between archival parts/scores and digital editions.
- **Era Cap:** RISM catalog skews heavily `<=18c`–`19c`, requiring era-balanced subsampling (`VARIANCE.md v5`) before training inclusion.

## Experiment & Transcript References

- **Experiments:** `experiments/2026-11-26T00-54-ablation-unlabeled-rism-rlvr/`, `experiments/2026-11-26T00-54-cut-rism-real-ink-v06/`, `experiments/2026-11-26T01-38-ov-39-rism-pseudolabel-threshold-sweep/`, `experiments/2026-11-27T05-20-iter14-v2a-bekern-rism-promoted-recipe/`, `experiments/2026-12-01T08-10-exp-d1-multicanvas-iiif-gold/`, `experiments/2026-12-03T11-18-exp-ssl01-rism-encoder-iter19/`.
- **Transcripts:** `dd842155-8931-4f97-9016-33cda7cc365a`, `0b1d164b-4636-4df0-87f3-ee3807ce2f60`, `0f52ff11-962a-412b-987b-d8fe27ee427c`, `3438c39e-ea80-471b-9f5a-c11f8e0292df`.
