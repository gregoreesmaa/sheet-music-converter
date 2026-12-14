# Goal — `sbb-berlin`

- **Target Domain:** Real handwritten archival music manuscripts from Staatsbibliothek zu Berlin — Preußischer Kulturbesitz (SBB Berlin, RISM siglum `D-B`), covering both 19c Romantic autographs (Schumann, Mendelssohn, Cornelius, Beethoven, Fanny Hensel) and early-20c handwritten manuscripts (Busoni, Reger, Pfitzner, Wolf-Ferrari, Wetz, Lincke, Humperdinck).
- **Target Era:** Primarily `20c_21c` (`100%` target in `HWFleet-04` to offset 18c–19c skew in `SLUB`/`BSB`/`ÖNB` under `VARIANCE.md v5`), plus `19c` Romantic autographs for targeted GOLD alignment.
- **Volume Hoped For:**
  - `HWFleet-04` (`fleet_04_sbb`): `20.0 GB` commercial-clean `20c_21c` PDM-1.0 manuscript quota.
  - `hw_scale_100x\archive_bsb_sbb`: joint BSB+SBB PDM-1.0 expansion wave.
  - Targeted GOLD waves (`imslp_sbb_wien_gold1`, `pdm-openscore-hw`): high-precision aligned SBB autographs matched against OpenScore Lieder / PDMX digital scores.
- **Intended Training / Eval Role:**
  - **Primary:** Era-balancing `20c_21c` real-HW pool for Noisy Student pseudolabeling (`real_hw_pseudo`) and RLVR (`rlvr_megacorp_unlabeled_10k.tar`).
  - **Secondary:** High-precision `real_hw_gold` training pages (`SBB_PPN833525425_c008`, `D-B` Lieder/chamber autographs) while strictly isolating held-out `suite31_hw` SBB Lieder (`hw-hensel-morgengruss-d-b`, `hw-mendelssohn-herbstlied-d-b`, `hw-beethoven-das-blumchen-wunderhold-d-b`, etc.).
