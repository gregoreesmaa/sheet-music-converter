# Progress — `negative-controls-corpus`

## Wave History & Verified Milestones
1. **Iter 14 Initial Negative Controls (`2026-11-26`, `neg-controls-iter14`):**
   - Built **`250`** synthetic negative-control pages via `tmp-train/mvd/gen_neg_controls_iter14.py` (`100` `blank_staves`, `34` `program_notes`, `33` `title_page`, `33` `lyrics`, `13` `blank_staves_heavy`, `13` `title_page_heavy`, `12` `ruled_paper`, `12` `blank_parchment`) stored at `D:\tmp\neg-controls-iter14\`.
2. **Phase-1 Re-Render Negative Controls (`2026-12-02`, `rerender_full_v1_neg_control`):**
   - Generated **`400`** `neg_control` pages (`pil_neg_control` / `neg_control@1.0`) as part of Phase-1 `rerender_full_v1` (`6,385` total pages, archived on HF `datasets/iter19/rerender_full_v1/`); **`54`** native `neg_control@1.0` rows (+ `5` `neg_controls_v3@3.0` from `variance_boost_1200` = `59`) are retained in `v5`.
3. **`VARIANCE.md v3+` Balanced Pool (`2026-12-03`, `neg-controls-v3`):**
   - Generated **`1,000`** 14-field canonical pages (`generator="neg_controls_v3@3.0"`) at `D:\tmp\neg-controls-v3\` with exact `50/50` clean/photo parity (`500` clean / `500` photo), `36%` `hard_confounder` (`360`), `32%` `blank_staves` (`320`), `32%` `prose_text` (`320`), and `733` `20c_21c` / `267` `19c` era tags.
4. **Targeted Hard Confounder Expansions (`2026-12-04`, NorthStar v0.3 Forensic Fixes):**
   - **`chord_lyric_hard_200` (`200` pages):** Built via `tmp-train/mvd/build_hard_chord_lyric_nc.py` (`100` clean / `100` photo, `35%` landscape) specifically to eliminate the sole NorthStar v0.3 NC failure (`nc03-hard-chord-lyric-01`).
   - **`program_notes_hard_200` (`200` pages):** Built via `tmp-train/mvd/build_hard_program_notes_nc.py` (`100` clean / `100` photo, `35%` landscape) specifically to eliminate `neg-program-notes-01` & `neg-program-notes-02` dense-prose NC failures.
5. **Active Training Integration & Eval Verification (`2026-12-06..14`):**
   - `iter29` manifest (`D:\tmp\uni_fullpage_iter29.jsonl`): `1,106` `neg_control` rows (`1.95%` of `56,665`).
   - Certified `v5` manifest (`D:\tmp\uni_fullpage_v3_140m_v5.jsonl`): **`1,709`** `neg_control` rows (**`2.93%`** of `58,352`, `0` missing files).
   - Downstream `OMR-NorthStar v0.3` NC gate: **`24 / 24` (`100%`, `0.0%` NMHR) PASS** locked on both `iter27_s2_6k` (`NS = 59.88`) and `iter29_s2_4k_reval_v2` (`NS = 62.46`).
   - Non-prose subset (`362` train + `38` val = `400` rows from `blank_staves_*`, `notebook_grid`, `unreadable_glare_blur`) also feeds `ProseLayoutHead` (`prose-layout-gt-corpus`) as empty-box negative controls.
