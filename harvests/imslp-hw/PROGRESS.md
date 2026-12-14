# Progress — IMSLP Handwritten Manuscript Crosswalk (`imslp-hw`)

## Harvest Timeline & Milestones
1. **Legacy `handwritten-500` Seed (`D:\tmp\real-hw-train\`):**
   - `4` Mozart String Quartet works (`hw-mozart-k428`, `k458`, `k465`, `k590`; `12` systems → `12` clean + `24` degraded strips = `36` images) paired from PD IMSLP + CC0 OpenScore; `5` eval works cleanly held out (`0` overlap).
2. **Phase 1 — Holograph Century Crosswalk (`D:\tmp\imslp_ppn_crosswalk\summary.json`):**
   - Scanned `7,104` unique holograph-century IMSLP pages against `94,565` indexed local digital scores.
   - Filtered out `4,961` without allowlisted PD MSS, `688` `death > 1950`, `212` unknown death, `16` eval-blocklist.
   - Yielded **`1,227` works / `1,487` allowlisted PD MSS files** (`1,279` with concrete upstream IDs; `19c: 1,117`, `20c_21c: 110`) and **`86` digital-score GOLD candidates** (`82` `19c`, `4` `20c_21c`; `75` with concrete IDs).
3. **Phase 2 — Full `Category:Manuscripts` Crosswalk (`D:\tmp\imslp_ppn_crosswalk\summary_full.json`):**
   - Indexed **`27,263`** `Category:Manuscripts` pages; scanned `+5,259` new wikitext pages (**`12,363` total pages parsed**; pre-filtered `958` `death > 1950`, `2,332` unknown death, `15` eval blocklist).
   - Yielded **`2,265` commercial-clean works / `2,773` allowlisted PD MSS files** (`2,258` with concrete upstream IDs) across: `SBB: 1,191`, `SLUB: 531`, `ONB: 479`, `BSB: 406`, `LoC: 82`, `CBNPolona: 37`, `SibleyScan: 27`, `Wienbibliothek: 20`.
   - Era split of the `2,265` works: **`19c: 1,689`**, **`<=18c: 404`**, **`20c_21c: 172`**.
   - Matched **`80` GOLD candidates** (`55` `19c`, `24` `<=18c`, `1` `20c_21c`; `65` with concrete ID; `14` net-new from `Category:Manuscripts`).
4. **Wave 1 Gold Alignment (`D:\tmp\imslp_sbb_wien_gold1\`):**
   - Queued `36` works, downloaded `279` canvases (`SBB`/`BSB`) + `68` Wienbibliothek Winterreise (`MHc-5391_vlid435712`) canvases (`494` `.jpg` total on disk).
   - Initial automated pass promoted `3` pages (`1` SBB `PPN833525425_c008` + `2` BSB `bsb00108334_c001/c002`); `221` canvases rejected on staff-count mismatch and additional canvases on DP tier1/tier2/tier3 gates.
   - Follow-up Wienbibliothek Winterreise alignment promoted **`18` pages** (`Wienbibliothek_MHc-5391_vlid435712/c010..c044.jpg`) into training (`21` total `real_hw_gold` pages from Wave 1 in `v5`).
5. **Wave 2 Download (`D:\tmp\imslp_mss_gold_w2\`):**
   - Downloaded **`10` new `19c` works / `91` canvases** (`9` ÖNB, `1` SBB; `1` skipped on IIIF `HTTPError`) paired with `10` `.mxl` files in `paired_manifest.jsonl`, awaiting single-page forced alignment.
   - **2026-12-14 CPU Model-Free + RowNet Probe (`D:\tmp\gold_rescue_2026_12_14\out_imslp_mss_gold_w2\`):** `0/10` accepted (`12` `rej_staff_mismatch` — mostly 1-staff choral/string partbooks vs 4–7 staff full scores; needs partbook-aware Kaggle `2×T4` symbolic DP).
6. **Current Training Inclusion (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`):**
   - **`22` rows total**: `21` `real_hw_gold` (`18` Wienbibliothek Winterreise + `2` BSB + `1` SBB) + `1` `pre_engraved` (`ia_imslp_imslp-romances-op94-schumann-robert_p0000.jpg`).
