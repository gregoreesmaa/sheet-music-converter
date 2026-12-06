# Execution Plan — `2026-12-06T13-38-v5wave-choir-unicode-lyrics`

## 1. Platform Chosen & Rationale

- **Wave Build, Rendering & Audit (Phase 1):** **Local CPU (Ryzen 7 7800X3D, 64 GB RAM, `D:\tmp\`)** — 0 GPU / 0 Colab CU cost. Estimated wall-clock: `~10–25 min` for candidate scanning, MusicXML->`bekern-full` conversion (`assembly-serialize.exe`), MuseScore/Verovio rendering + `photo-degrade.exe --profile-mix variance_v4`, and `audit_hw_variance.py --strict --v5-10d`.
- **Downstream SFT Verification (Phase 2 — `iter27+`):** Merged into the `iter27+` flagship training manifest on **Colab A100/H100** or **Local RTX 4080 SUPER (BF16, `--no-cudnn`)** after passing the mandatory `optimize-training-perf` 20-step perf gate.

---

## 2. Identifiers for Follow-Up Queries

- **Local Workspace & Output Dir:** `D:\tmp\v5wave_choir_unicode\`
  - Manifest: `D:\tmp\v5wave_choir_unicode\manifest.jsonl`
  - Wave Audit JSON: `D:\tmp\v5wave_choir_unicode\audit_report.json`
  - Full `audit_hw_variance` Report: `D:\tmp\v5wave_choir_unicode\variance_v5_report.json`
  - Log path: `D:\tmp\v5wave_choir_unicode\build.log`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-38-v5wave-choir-unicode-lyrics.json`
  - Staged dataset tarball: `datasets/v5wave_choir_unicode_lyrics.tar`
  - Wave audit JSON: `evals/2026-12-06T13-38-v5wave-choir-unicode-lyrics_audit.json`

---

## 3. Required Training & Eval Data

- **Commercial-Clean PD Candidate Pools (Zero `CC-BY-NC`, Zero Quarantine):**
  - `CPDL-PD` (Choral Public Domain Library — verified `PDM 1.0` / `Public Domain`, composer & lyricist death `<= 1950`, SATB / SSA / TTBB / sacred & secular multi-verse motets/chorales).
  - `OpenScore Lieder` (`CC0 1.0` — German/French/Italian/Nordic vocal-piano art songs).
  - `PDMX-CC0` (`CC0 1.0` — vocal/choral/hymnal subset filtered for `<lyric>` + clean `<rights>`).
  - `Polona` (`PDM 1.0` — Polish/European archival PD choral & vocal editions).
  - `Mutopia-CC0` (`CC0 1.0` / `PDM 1.0` — chorales, hymns, and vocal works).
- **Eval Isolation:** Zero overlap with `Global EvalBlocklist` (`suite31_hw` 45p, `NorthStar v0.3` 261p, `Vault-60`, `gate20`, `mozart-k458`).
- **Target Wave Quotas:**
  - `choral_melisma_multiverse`: **`0 -> >= 150` pages** (`>= 5` unique works; clears `VARIANCE.md v5` `t=3` blind spot).
  - `choral_v3plus`: **`>= 2.0%`** of merged corpus (`>= 0.8%` `VARIANCE.md v5` `[P1]` floor, targeting `>= 2.0%` for strong `text_decoder` supervision).
  - Unicode diacritics / multilingual scripts: **`>= 25.0%`** of vocal/choral pages (covering Estonian/Finnish, German, French, Italian, Latin, Polish, Cyrillic, Greek, CJK; `0` tofu boxes via zero-tofu OFL fonts).
  - Hygiene: `100%` `layer_mask == 15`, `0` `U+FFFD` / `U+26A0`, `0` copyright `<dir>` leaks, `0` `<harm>`-in-`<dir>` leaks, `65/35` photo/clean parity (`*_photo.jpg` suffix rule).

---

## 4. Exact Launch Commands & Verification

### Step 1: Verify Unit Tests (CPU)
```powershell
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_build_v5wave_choir_unicode.py -v
```

### Step 2: Filter, Normalize & Audit Candidate Choir/Vocal Rows
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/build_v5wave_choir_unicode.py `
  --input D:\tmp\sources\cpdl_pd_candidates.jsonl D:\tmp\sources\openscore_lieder_candidates.jsonl D:\tmp\sources\pdmx_cc0_vocal_candidates.jsonl D:\tmp\sources\polona_choral_candidates.jsonl `
  --out D:\tmp\v5wave_choir_unicode\manifest.jsonl `
  --report-out D:\tmp\v5wave_choir_unicode\audit_report.json `
  --strict-quotas
```

### Step 3: Full `VARIANCE.md v5` Strict Audit on Merged `iter27+` Manifest
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/audit_hw_variance.py `
  --manifest D:\tmp\v5wave_choir_unicode\manifest.jsonl `
  --strict --v5-10d `
  --emit-deficits D:\tmp\v5wave_choir_unicode\variance_v5_deficits.json `
  --out-json D:\tmp\v5wave_choir_unicode\variance_v5_report.json
```

---

## 5. Checkpointing & Remote HF Sync Plan

- All JSONL manifests and JSON reports are written atomically (`*.tmp` -> `os.replace`) on `D:\tmp\v5wave_choir_unicode\` (zero bytes on `C:`).
- Upon passing `--strict-quotas` and `audit_hw_variance.py --strict --v5-10d`, pack images + manifest into `D:\tmp\v5wave_choir_unicode\v5wave_choir_unicode_lyrics.tar` and upload to Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`, `datasets/v5wave_choir_unicode_lyrics.tar`) for reproducible Colab/Modal/Local `iter27+` training.
- For downstream `iter27+` GPU training runs consuming this wave, enforce `--save-every-minutes 5.0` (raw + EMA atomic checkpoints) and rolling HF sync every `10–15 min`.

---

## 6. Evaluation Gate & Decision Tree

- **Phase 1 (Data Wave Gate — Required before `iter27+` merge):**
  - `choral_melisma_multiverse >= 150` pages (`>= 5` unique works)
  - `choral_v3plus >= 2.0%`
  - `diacritics_pct >= 25.0%`
  - `layer_mask == 15` on `100%` of rows, `0` `U+FFFD`/`U+26A0`, `0` copyright `<dir>` leaks, `0` license/quarantine violations, `0` eval overlap
  - `audit_hw_variance.py --strict --v5-10d` exits `0`
- **Phase 2 (Model Eval Gate on `iter27+` — `NorthStar v0.3` 261p + `suite31_hw` 90p):**
  - **PROMOTE:** `lyr F1` lifts from **`0.013 -> >= 0.25`** (zero UTF-8 repetition loops in `<sys_lyr>`), `choral_melisma_multiverse >= 150p`, `24/24 NC PASS` preserved, and `NS v0.3` / `suite31_hw` note F1 shows no regression (`>= -0.2 pt` vs baseline).
  - **ITERATE:** If `lyr F1` lands in `[0.10, 0.25)` or UTF-8 loop artifacts persist on `v3+` stacks -> combine with `Arch-V3-4` (`text_decoder` byte-level n-gram anti-loop guard) and expand non-Latin/Baltic/Nordic vocal coverage in a follow-up wave.
  - **DISCARD:** If lyric supervision degrades core printed/HW note F1 by `> 1.0 pt` or breaks `24/24 NC PASS` -> inspect `layer_mask` loss weighting and revert wave weight before re-queuing.
