# Pointers — `negative-controls-corpus`

## Local Disk Artifacts (`D:\tmp\`)
- **Balanced `v3` Pool (`1,000` rows):**
  - Manifest: `D:\tmp\neg-controls-v3\manifest.jsonl` (`1,000` lines)
  - Images: `D:\tmp\neg-controls-v3\pages\` (`1,000` files)
- **Hard Chord-over-Lyric Pool (`200` rows):**
  - Manifest: `D:\tmp\neg-controls-v3\chord_lyric_hard_200\manifest.jsonl` (`200` lines)
  - Images: `D:\tmp\neg-controls-v3\chord_lyric_hard_200\pages\` (`200` images + params)
- **Hard Program-Notes Pool (`200` rows):**
  - Manifest: `D:\tmp\neg-controls-v3\program_notes_hard_200\manifest.jsonl` (`200` lines)
  - Images: `D:\tmp\neg-controls-v3\program_notes_hard_200\pages\` (`200` images + params)
- **Legacy `iter14` Pool (`250` rows):**
  - Manifest: `D:\tmp\neg-controls-iter14\manifest.jsonl` (`250` lines)
  - Images: `D:\tmp\neg-controls-iter14\pages\` (`250` files)
- **Phase-1 Re-Render NC Slice (`54` + `5` rows in `v5`):**
  - `D:\tmp\rerender_full\phase1_printed_10k\pages\nc_*.jpg` (`54` rows)
  - `D:\tmp\rerender_full\variance_boost_1200\pages\neg_controls_v3\pages\` (`5` rows)
- **Active Training Manifests:**
  - Certified `v5` (`1,709` NC rows): `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`
  - Legacy `iter29` (`1,106` NC rows): `D:\tmp\uni_fullpage_iter29.jsonl`

## Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`)
- Phase-1 `rerender_full_v1` archive (incl. `400` `neg_control` pages): `datasets/iter19/rerender_full_v1/`

## Repo Scripts & Tests
- Generators:
  - `tmp-train/mvd/gen_neg_controls_iter14.py` (`neg_controls_v3@3.0` + legacy `iter14`)
  - `tmp-train/mvd/build_hard_chord_lyric_nc.py` (`chord-lyric-nc@1.0`)
  - `tmp-train/mvd/build_hard_program_notes_nc.py` (`program-notes-nc@1.0`)
- Inference Gate & Variance CI:
  - `tmp-train/mvd/neg_control_gate.py`
  - `tmp-train/mvd/audit_hw_variance.py` & `tmp-train/mvd/variance_v5_10d.py`
- Unit Tests:
  - `tmp-train/mvd/test_gen_neg_controls_v3.py`
  - `tmp-train/mvd/test_neg_control_gate.py`
- Companion Photo-Degrade Engine: `C:\Users\grego\projects\doc-photo-degrade` (`doc-photo-degrade@d49019e`)
