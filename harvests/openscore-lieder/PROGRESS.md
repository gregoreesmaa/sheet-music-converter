# Progress — `openscore-lieder`

## Acquisition & Processing Timeline
1. **Initial `big500` Subset (`data-gen/score-corpus/big500/`):**
   - Extracted `500` `.mscx` Lieder scores (`ds0001`–`ds0500`, mapped in `big500/index.csv`) and rendered `2,549` clean PNG pages + `500` MusicXML ground-truth files into `big500-renders/`.
2. **Full Repository Bulk Acquisition (`2026-10-24`, `mscx-5000`):**
   - Cloned `OpenScore/Lieder` at commit `38c5db510224d9facdc4b08d741fc788cfb58ea8` (HEAD `2026-09-09`) into `D:\tmp\openscore-lieder\` (`1,352` `.mscx` + `1,462` `.mscz` + `1,462` `.mxl` across `127` composer directories).
   - Deduplicated against `big500/` via CRLF→LF normalized SHA-256 (`500/500` exact overlap recorded in `overlap-big500.csv`); kept **`852` `.mscx` + `1,462` `.mscz` = `2,314`** unique files in `data-gen/score-corpus/mscx-5000/OpenScore-Lieder/`.
3. **Eval-Safe `T3.2` Multi-Font Render Farm (`t32-corpus-manifest.json`):**
   - Excluded `test-works` and `14` `gate20` upstream `lc*` works, selecting **`2,076` Lieder files** (`quarantine_pass: True`) for multi-font MuseScore 4 rendering into `data-gen/score-corpus/t32-renders/` (`89,047` PNG+SVG pages total across Lieder + StringQuartets).
4. **Multi-Engraver & Phone-Photo Expansion (`iter10–iter29`):**
   - Re-rendered across `MuseScore 4.x`, `Verovio 6.4.1` (`Bravura`, `Petaluma`, `Gootville`, `Leipzig`), `OSMD 1.8.x`, and `LilyPond 2.24.4`, plus `doc-photo-degrade` phone-photo synthesis (`D:\tmp\rerender_full\phase1_printed_10k\`, `D:\tmp\verovio_engraved_wave1\`, `D:\tmp\corpus100k\`).
5. **EU `life+70` Lyricist Audit & Hard-Block (`2026-12-04`, `cecdf9e`):**
   - Identified and permanently purged 3 post-1950 EU-copyrighted lyricist works (`lc6245973` Erich Jansen d.1968, `lc6198815` Bruce Blunt d.1957, `lc6990723` Jean Cocteau d.1963); added as `[P0]` hard-blocks in `tmp-train/mvd/audit_hw_variance.py`.
6. **Active `v5` Manifest Promotion (`2026-12-08..14`):**
   - Promoted **`2,436` printed/pre-engraved rows** into `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (down slightly from `2,518` in `iter29` due to `v5` era/domain balancing), alongside `10,647` downstream `hw_sim`/`synth_hw` rows and `60` `real_hw_gold` rows (tracked in `hw-score-sim-synth` and `openscore-hw-matches`).
