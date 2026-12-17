# Reasoning — `openscore-string-quartets` (OSSQ-OMR Real-HW Manuscript Autographs)

## License & Commercial Clearance (`CC0-1.0` Symbolic + Verified PD/PDM-1.0 Archival Scans)
- **Upstream Corpus:** `MALerLab/ossq-omr` (`D:\tmp\ossq_omr\repo\`), a fork of `OpenScore/StringQuartets` releasing all MuseScore/MusicXML annotation sources and derived symbolic formats under **Creative Commons Zero (`CC0-1.0`, `LICENSE.txt`)**.
- **Underlying Works & Verified Institutional Manuscript Scans (`4× Staatsbibliothek zu Berlin D-B [PDM-1.0]` + `2× Musik- och teaterbiblioteket Sweden [PD]`):** All `6` manuscript-type (`type == 0` in `data/scanned_score_types.tsv`) string quartets are 19th-century public-domain instrumental works (no vocal lyrics, zero copyright/life+70 ambiguity):
  1. `sq7313978` — Elfrida Andrée, *String Quartet in A major* (1861, IMSLP `#415720`, 57 PDF pages on disk)
  2. `sq7577795` — Fanny Hensel (Mendelssohn), *String Quartet in E-flat major, Op. 277* (IMSLP `#746532`, 46 PDF pages on disk)
  3. `sq7551068` — Amanda Maier, *String Quartet in A major* (IMSLP `#562387`, 69 PDF pages on disk)
  4. `sq8818128` — Emilie Mayer, *String Quartet in A major* (IMSLP `#748465`, 43 PDF pages on disk)
  5. `sq7556360` — Emilie Mayer, *String Quartet in E minor* (IMSLP `#327005`, 17 PDF pages on disk)
  6. `sq7588853` — Emilie Mayer, *String Quartet in D major* (IMSLP `#748464`, no manuscript PDF on disk; printed renders only)

## Strict Eval-Leakage Exclusion Verification (`0` Overlaps)
- Verified against **`OMR-NorthStar v0.3`** (`D:\tmp\northstar-eval-pack-v0.3\manifest.json`, `v03_eval_blocklist.json`), **`Vault-60`** (`D:\tmp\northstar-vault-60\manifest.json`), **`suite31_hw`**, and **`sq-stage-exclusion-report.json`**:
  - **ZERO overlaps** for all `6` manuscript works (`sq7313978`, `sq7577795`, `sq7551068`, `sq8818128`, `sq7588853`, `sq7556360`).
  - *(Note: historical NorthStar v0.2 included two Fanny Hensel Lieder — `hensel-im-herbste` and `hensel-morgengruss` — NOT her String Quartet Op. 277; and NorthStar v0.3 HWM quartets are Beethoven Op. 135, Mozart K.387/421/458/464, Schubert D.810 — none of which are among these 6 manuscript works.)*

## CPU Model-Free Alignment & Eyeball QA Results (2026-12-17)
Ran `tmp-train/mvd/modelfree_slicer.py` (CPU-only, `--workers 4`, `--min-dp-margin 0.005 --min-sys-score 0.30`) on the opening 12 pages of all 5 on-disk manuscript PDFs (`60` pages):
- **`sq8818128` (Emilie Mayer, String Quartet in A major):** **`3` full-page 4-staff landscape manuscript pages ACCEPTED** (`p002`: `m=[0, 19)`, `sbs=[[0,7],[7,14],[14,19]]`, `score=0.546`, `dp_margin=0.015`; `p003`: `m=[19, 34)`, `sbs=[[19,24],[24,29],[29,34]]`, `score=0.617`, `dp_margin=0.015`; `p004`: `m=[34, 50)`, `sbs=[[34,39],[39,44],[44,50]]`, `score=0.565`, `dp_margin=0.020`).
  - **3-Way Visual Eyeball QA:** Manually inspected `p002`, `p003`, and `p004` (`Un poco Adagio` → `Allegro moderato`, 3 sharps, 4 staves, 3 systems/page) — every single barline count (`7+7+5`, `5+5+5`, `5+5+6`) matches the manuscript 100%.
  - Re-exported all `9` systems via `assembly-serialize.exe bekern --full` + `bekern_canon.canonicalize_bekern()` + `bekern-decode` (`3/3` pages `rust_compile_ok=true`, `layer_mask=15`, `domain="real_hw_gold"`, `era="19c"`, `tier="T4_quartet_satb"`).
- **Remaining 4 on-disk manuscript works (deferred — genuine alignment blockers, zero forced guesses):**
  - `sq7577795` (Hensel Op. 277): IMSLP `#746532` scan is 1-staff partbooks (`counts=[1]*10`), not a 4-staff full score; requires partbook-split alignment.
  - `sq7556360` (Mayer E minor): On-disk PDF begins at manuscript page 15 (mid-work / Finale), not measure 1 (`m_start=0`).
  - `sq7313978` (Andrée A major): Opening `p003` has a 2-line Swedish bottom footnote causing `counts=[4,4,4,1]` staff-count mismatch; candidate for footnote-crop or RowNet rescue in a future wave.
  - `sq7551068` (Maier A major): Dense/skewed staves (`counts=[7,4,1]`, `[4,3,4]`); candidate for RowNet neural rescue in a future wave.
