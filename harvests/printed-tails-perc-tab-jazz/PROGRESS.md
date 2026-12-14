# Progress — `printed-tails-perc-tab-jazz`

## Timeline & Completed Milestones
1. **Legacy `iter15-variance-tail-2k` (`2026-11-28`):** Rendered **`2,000`** portrait/landscape tail pages (`1,562` unique works: `1,329` solo 1-staff, `845` rare clef, `589` rare meter, `411` extreme key, `353` ensemble 5+st) in legacy `bekern-v2a` (`0` rows carried into `v5` `bekern-full`).
2. **`rerender_full` Printed Tail Waves (`2026-12-01..03`):** Generated and promoted `bekern-full` multi-renderer (`MuseScore 4` / `Verovio` / `OSMD`) tail pools:
   - `jazz_slash_600`: `596` generated → **`556`** certified in `v5` (`384` photo / `172` clean).
   - `perc_tab_rare_500`: `490` generated → **`447`** certified in `v5` (`309` photo / `138` clean).
   - Companion tails: `pd_landscape_600` (`598` → `538` in `v5`), `nonlatin_unicode` + `v2` (`686` → `700` in `v5`), `pdmx_quota_renders` (`782` in `v5`), `instruments_5k` (`1,738` → `1,590` in `v5`).
3. **`iter24_printed_tails` (`2026-12-04`):** Staged `210` scores → rendered `219` pages → **`201`** certified in `v5` (`139` photo / `62` clean).
4. **`V4Wave-01..03` (`iter25_v4_waves`, `2026-12-04..05`):** Eliminated all `3 -> 0` `VARIANCE.md v4` zero-cell blind spots:
   - `bigband_jazz` (`V4Wave-01`, `pdmx_cc0_original_bigband_v4`): `343` generated → **`332`** in `v5` (`76` works, `214` landscape / `118` portrait, `215` photo / `117` clean).
   - `pvg_tab` (`V4Wave-02`, `v4_wave_pvg_tab`): `287` generated → **`279`** in `v5` (`185` photo / `94` clean).
   - `cutaway_parts_perc` (`V4Wave-03`): `251` generated → **`242`** in `v5` (`v4wave03_cutaway`: `110`, `v4wave03_stand_part`: `75`, `v4wave03_percussion_1line`: `57`; `156` photo / `86` clean).
5. **Inference Grammar Fix (`f40ffea`, `2026-12-09`):** Fixed `allow_percussion_tab=True` in `eval_uni_suite31.py` & `bar_kv_rewind.py` (unmasking `unpitched`, `nh-x`, `nh-slash`, `TAB_STRINGS`, `TAB_FRETS`), recovering `percussion-02`/`03` & `jazz-slash-02` on `OMR-NorthStar v0.3` (`iter29_s2_4k_reval_v2` `NS = 62.46`).
6. **Queued Next Wave — `EXP-D23` (`2026-12-06`, `PLAN.md`):** Planned `~2,000p` `VARIANCE v5 (10D)` CPU wave (`V5Wave-Jazz-BigBand` `~1,600p` + `10D` tail micro-waves `~400p`: `tacet_squiggle`, `organ_3staff_pedal_xstaff`, `pop_pvg_nav_volta`, `hw_sim × tab_guitar`, `cutaway_part_multirest`, mid-piece `<pickup>`, ossia distractors).
