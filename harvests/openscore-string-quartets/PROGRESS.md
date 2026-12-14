# Progress — `openscore-string-quartets`

## Acquisition & Processing Timeline
1. **Full Repository Bulk Acquisition (`2026-10-24`, `mscx-5000`):**
   - Cloned `OpenScore/StringQuartets` at commit `2614b0b2958dd1ce3f52e172a43e5f4d0e29570f` (HEAD `2026-10-06`) into `D:\tmp\openscore-sq-repo\` (`122` `.mscx` + `74` `.mscz` = `196` score files, plus `196` `.mxl` and `980` `.pdf`, across `63` composer directories; top composers: Haydn `38`, Mozart `23`, Dvořák `18`, Beethoven `12`, E. Mayer `9`, Schubert `8`).
   - Verified zero overlap with `big500` or `OpenScore-Lieder`; copied all **`196` files** into `data-gen/score-corpus/mscx-5000/OpenScore-StringQuartets/`.
2. **Eval-Safe Staging & Quartet Blind-Spot Fix (`T1.6a`, `sq-stage-exclusion-report.json`):**
   - Computed strict work-level exclusion union of **`26` scores** (`24` `test-works` + `3` `gate20` `sq*` works), leaving **`170` non-excluded scores** (`75` 4-part + `30` other multi-part).
   - Staged `70` non-excluded `.mscx` scores into `data-gen/score-corpus/sq-stage-in/` and rendered `3,209` PNG + `3,209` SVG pages + `69` MusicXML ground-truth files into `data-gen/score-corpus/sq-renders/`.
3. **Joint `T3.2` Multi-Font Render Farm (`t32-corpus-manifest.json`):**
   - Selected all **`170` non-excluded quartet files** (`quarantine_pass: True`) into `data-gen/score-corpus/t32-stage/` and rendered across multiple SMuFL fonts into `data-gen/score-corpus/t32-renders/`.
   - *(Note: downstream `iter20_prep` manifest ingestion inherited the legacy tag `source_id="t32farm_lieder"` on `361` printed `sq*` pages.)*
4. **MalerLab OSSQ OMR Derivative Integration:**
   - Incorporated **`107` printed rows** (`106` `malerlab_ossq_omr` + `1` `c100k_malerlab_ossq_omr`) rendered via `MuseScore 4` into `D:\tmp\rerender_full\phase1_printed_10k\`.
5. **Active `v5` Manifest Promotion (`2026-12-08..14`):**
   - Promoted **`549` printed rows** into `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (vs `564` printed rows in `iter29`), alongside `2,918` downstream `hw_sim`/`synth_hw` `T4_quartet_satb` rows (`cont_clef_sq`) and `3` `real_hw_gold` rows (tracked in `hw-score-sim-synth` and `openscore-hw-matches`).
