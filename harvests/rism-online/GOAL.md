# Goal — `rism-online`

- **Target Domain:** Real handwritten archival music manuscripts (full-page scans across solo, keyboard, vocal/choral, chamber, and orchestral scores) discovered and indexed via the RISM Online federated catalog (`rism.online`).
- **Target Era:** Multi-century (`<=18c`, `19c`, and `20c_21c`), subject to `VARIANCE.md v5` real-HW era caps (`<=18c <= 45%`, `19c >= 20%`, `20c_21c >= 35%`, `unknown <= 5%`).
- **Volume Hoped For:**
  - Route A (`harvest_rism_pdm.py`): `16,000` verified PDM-1.0 manuscript pages with Plaine & Easie (PAE) metadata/incipits.
  - Scale-up IIIF harvest (`harvest_rism_iiif_50k.py` & mega-corpus RISM fleets): `50,000+` commercial-clean unlabeled pages across allowlisted holding libraries (`D-Dl`, `D-B`, `D-Mbs`, `A-Wn`, `PL-Wn`, `CH-*`).
  - GOLD matching (`match_rism_20k_gold.py`, `rism-gold-multicanvas`, `rism_bulk_gold`): multi-page real-HW GOLD pairs aligned to open digital MusicXML/MEI scores.
- **Intended Training / Eval Role:**
  - **Primary:** Unlabeled real-HW pool for self-supervised visual pretraining (`I-JEPA` / `V-JEPA 2.1` / `LeJEPA`), CUT sim2real ink transfer, RLVR (`GRPO` / `DAPO`), and verifier-gated Noisy Student pseudolabeling (`real_hw_pseudo`).
  - **Secondary:** High-precision real-HW GOLD (`real_hw_gold`) only where full-page digital scores pass visual staff-count + forced `[m_start, m_end)` alignment + eyeball QA (`.agents/skills/hw-gold-harvest/SKILL.md`).
  - **Standing Rule:** RISM PAE incipits are opening-staff metadata only and MUST NEVER be counted or trained as full-page supervised labels (`rism-pdm-hw-intl` is quarantined in CI).
