# Goal — `slub-dresden`

- **Target Domain:** Real handwritten archival music manuscripts from SLUB Dresden — Saxon State and University Library (RISM siglum `D-Dl`), spanning Baroque, Classical, Romantic, and early-20c keyboard, vocal/choral, chamber, and orchestral scores (notably high landscape and 3+ staff density).
- **Target Era:** Multi-century (`<=18c`, `19c`, `20c_21c`), with `HWFleet-02` targeting `<=18c <= 35%`, `19c >= 25%`, `20c_21c >= 35%`, `unknown <= 4%`, `landscape >= 30%`, and `3+ staves >= 50%` under `VARIANCE.md v5`.
- **Volume Hoped For:**
  - `HWFleet-02` (`fleet_02_slub`): `22.0 GB` commercial-clean PDM-1.0 manuscript quota.
  - `hw_scale_100x\archive_slub`: targeted SLUB Dresden PDM-1.0 expansion wave (`~1.4k` unique RISM works queued).
  - Targeted GOLD promotion: 18c–19c SLUB autographs/copies (including J. S. Bach WTC with soprano C1 clef conversion + watermark-footer cropping via `promote_slub_bach_gold.py`, and `D-Dl_211009018`).
- **Intended Training / Eval Role:**
  - **Primary:** High-density multistaff & landscape real-HW pool for Noisy Student pseudolabeling (`real_hw_pseudo`) and RLVR (`rlvr_megacorp_unlabeled_10k.tar`).
  - **Secondary:** Eyeball-verified `real_hw_gold` / near-gold pairs (`bach_slub_v24_dp`, `slub-dresden_211009018`) for supervised fine-tuning.
