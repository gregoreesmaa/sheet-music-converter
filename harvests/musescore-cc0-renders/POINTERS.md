# Pointers — `musescore-cc0-renders`

## External On-Disk Render Pools (`D:\tmp`, outside git)
- `D:\tmp\iter25_v4_waves\font10x_overnight_7k\manifest.jsonl` — `7,000` MuseScore 4.7.7 `Font10x` rows (`6,788` in `v5`)
- `D:\tmp\iter25_v4_waves\font10x_wave_{a,b,c}\manifest.jsonl` — `899` `Font10x` rows (`869` in `v5`)
- `D:\tmp\iter25_v4_waves\pvg_tab\manifest.jsonl` — `287` PVG/TAB rows (`279` in `v5`)
- `D:\tmp\iter25_v4_waves\cutaway_parts_perc\manifest.jsonl` — `251` cutaway/stand-part/1-line percussion rows (`242` in `v5`)
- `D:\tmp\rerender_full\phase1_printed_10k\manifest.jsonl` — `6,385` multi-renderer rows (`2,519` MuseScore in `v5`)
- `D:\tmp\rerender_full\instruments_5k\manifest.jsonl` — `1,738` rows (`493` MuseScore in `v5`)
- `D:\tmp\rerender_full\nonlatin_unicode_boost\` (`271`) & `nonlatin_unicode_boost_v2\` (`415`) — `661` multilingual rows in `v5`
- `D:\tmp\rerender_full\{jazz_slash_600,pd_landscape_600,perc_tab_rare_500,multilingual_l3_500,variance_boost_1200,t4_bach_fb_240}\` — Targeted MuseScore 4.x waves
- `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` — Certified `v5` SFT manifest (`15,462` MuseScore rows; `15,304` `CC0-1.0`)

## Repo Rendering Engine, Scripts & Policy Docs
- [data-gen/score-render](file:///c:/Users/grego/projects/sheet-music-converter/data-gen/score-render) — Rust headless `musescore-batch` renderer (`--musescore-fonts`, `--musescore-text-fonts`, `--musescore-page-sizes`, `--musescore-dpi`)
- [tmp-train/mvd/build_full_rerender_v1.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_full_rerender_v1.py) — Multi-renderer `rerender_full` wave builder
- [tmp-train/mvd/build_pvg_leadsheet_wave.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_pvg_leadsheet_wave.py) & [tmp-train/mvd/render_nonlatin_unicode_boost.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/render_nonlatin_unicode_boost.py) — Targeted MuseScore 4 wave builders
- [tmp-train/mvd/build_v3_140m_v5_manifest.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_v3_140m_v5_manifest.py) — Certified `v5` manifest assembler
- [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md) & [docs/DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md) — Offline GPL boundary & `Font10x` variance spec
