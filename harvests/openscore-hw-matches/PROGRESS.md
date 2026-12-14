# Progress — OpenScore & Sibling PDM Handwritten Matches (`openscore-hw-matches`)

## Harvest Timeline & Milestones
1. **Route B — OpenScore Lieder × PDM 1.0 (`tmp-train/mvd/harvest_pdm_openscore.py`, `D:\tmp\pdm-openscore-hw\`):**
   - Matched **`53` real handwritten works / `271` full-page scans** (`87` portrait / `184` landscape; `44` autographs, `9` copyists/annotated; `50` SBB Berlin + `3` SLUB Dresden; `100%` `PDM 1.0` × `CC0-1.0`; `15` portrait holdout candidates).
2. **Unified Real-HW Corpus Integration (`tmp-train/mvd/incorporate_openscore_hw.py`, `D:\tmp\real-hw-corpus\`):**
   - Merged `48` OpenScore Lieder train works (`252` full pages: `68` portrait / `184` landscape; `47/48` `bekern` decode ok; `5` works held out) with `4` legacy Mozart String Quartet works (`12` clean + `24` degraded strips = `36` images from `D:\tmp\real-hw-train\`) into `D:\tmp\real-hw-corpus\all_labeled_hw.jsonl` (**`52` works / `288` images**, `0` eval overlap).
3. **OpenScore StringQuartets × PDM 1.0 (`tmp-train/mvd/harvest_openscore_sq_hw.py`, `D:\tmp\pdm-openscore-sq-hw\`):**
   - Indexed `179` OpenScore SQ works (`16` excluded for eval isolation → `163` eligible).
   - Matched **`8` commercial-safe 4-staff string quartet works / `96` pages** (`60` portrait / `36` landscape; `7` SBB Berlin + `1` BSB Munich; `4` autographs + `4` manuscript copies; `8/8` `bekern` decode pass; `0` eval overlap; `100%` `PDM 1.0` × `CC0-1.0`).
4. **Sibling Corpus — Bach Chorales + NIFC Chopin × PDM 1.0 (`tmp-train/mvd/harvest_bach_chopin_hw.py`, `D:\tmp\pdm-bach-chopin-hw\`):**
   - Matched **`48` works / `376` pages** (`244` portrait / `132` landscape; `30` Bach chorales = `240` pages [`29` SBB + `1` SLUB]; `18` NIFC Chopin = `136` pages [Polona]; `48/48` `bekern` decode pass; `0` eval overlap; `100%` `PDM 1.0`).
5. **Model-Free & Forced Single-Page Alignment (`D:\tmp\real-hw-gold-modelfree-iter16b-v2.4\` & `v3_140m_v5`):**
   - Single-page forced alignment proved highly selective (e.g., `iter16b-v2.4` evaluated `302` input gold matches across corpora, rejecting `296` on staff mismatch and `106` on Verovio render checks, accepting `8`).
   - Currently promoted into **`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`**: **`10` single-page aligned `real_hw_gold` pages** (`7` from `D:/tmp/pdm-openscore-hw/pages` + `3` from `D:/tmp/pdm-openscore-sq-hw/pages`, up from `6` in `uni_fullpage_iter29.jsonl`).
   - **Note on non-HW usage:** OpenScore Lieder/SQ digital `.mscx`/`.mxl` files also back `~1,747` printed re-render rows (`rerender_full_v1_*`, `verovio_wave1`, `lilypond_pdmx_w1`) and `~435` `hw-score-sim` synthetic HW rows in `v5`, which are tracked separately from real-HW manuscript matches.
