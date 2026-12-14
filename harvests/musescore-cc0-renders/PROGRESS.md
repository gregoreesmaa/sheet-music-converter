# Progress — `musescore-cc0-renders`

- **Early Corpus & `corpus100k` Waves (`2026-11`):**
  - Rendered initial OpenScore Lieder (`t32farm_lieder`: `1,129` in `v5`; `c100k_openscore_lieder`: `56`), PDMX quota sample (`pdmx_quota_renders`: `782` in `v5`), and `corpus100k/rendered_iter10` (`47` in `v5`) via headless `MuseScore 4.4` (`data-gen/score-render` `-j` batch mode, `--musescore-dpi 300`, per-process `TEMP/TMP` shards).
- **`rerender_full_v1` Targeted Printed Waves (`D:\tmp\rerender_full\`):**
  - Executed `build_full_rerender_v1.py` across `11` targeted waves (`phase1_printed_10k` `6,385` multi-renderer total / `2,519` MuseScore in `v5`; `instruments_5k` `1,738` / `493`; `nonlatin_unicode_boost` `271` / `263`; `nonlatin_unicode_boost_v2` `415` / `398`; `jazz_slash_600` `596` / `168`; `pd_landscape_600` `598` / `157`; `perc_tab_rare_500` `490` / `142`; `multilingual_l3_500` `500` / `140`; `variance_boost_1200` `372` / `97`; `t4_bach_fb_240` `240` / `70`), contributing **`4,608` `rerender_full_v1_musescore4`** + **`661` `nonlatin_unicode*`** rows to `v5`.
- **`Font10x` Zoo & `V4Wave` Rollout (`2026-12-04..05`, `D:\tmp\iter25_v4_waves\`):**
  - Expanded font zoo 10× to `353` OFL/permissive fonts (`sheet-music-converter@d7b0362`, `60` SMuFL music × `102+` text fonts, Cyrillic/Greek/CJK/Hebrew/Arabic zero-tofu).
  - Rendered `font10x_wave_{a,b,c}` (`899` on disk → `869` in `v5`), `font10x_overnight_7k` (`7,000` on disk → `6,788` in `v5`), `pvg_tab` (`287` → `279` in `v5`), and `cutaway_parts_perc` (`251` → `242` in `v5`).
- **2026-12-13..14 (`v5` Certified Manifest Integration):**
  - **`15,462` MuseScore-rendered printed rows** (`26.50%` of `58,352`; **`15,304` `CC0-1.0`** = `98.98%`) certified `EXIT 0` in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`15,922` rows in `D:\tmp\uni_fullpage_iter29.jsonl`).
