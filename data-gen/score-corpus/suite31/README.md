# suite31 & suite31+hw — Frozen Printed & Companion Handwritten OMR Eval Suite

This directory holds the **frozen 31-piece head-to-head printed OMR benchmark** (`suite31_manifest.json`) and its **modified 45-piece handwritten-expanded benchmark** (`suite31_hw_manifest.json`, adding 14 real historical handwritten manuscripts; `suite31_hw_only_manifest.json` for the 14 HW pieces alone).

> [!IMPORTANT]
> **Active `UniOMR` Goal ([`goal.md`](../../../goal.md)):** Reach **`HW11v` Handwritten Strict Note F1 `>= 0.85`** (clean & photo), **Printed `>= 0.96`**, and **`OMR-NorthStar v0.3 NS >= 80`** (`24/24` Negative Controls `0.0% NMHR`, `Prose/OCR Recall >= 0.96`) via [`eval_uni_suite31.py`](../../../tmp-train/mvd/eval_uni_suite31.py) on `suite31_hw_manifest.json` (`90` pages).

---

## 1. Frozen vs. Companion Manifest Rules

| Manifest | Pieces | Mutability | Purpose |
| :--- | :---: | :--- | :--- |
| `suite31_manifest.json` | **31** | **FROZEN (READ-ONLY)** | Head-to-head benchmark vs. Sheetly, Audiveris, and oemer. **NEVER edit this file or any file under `clean/`, `photo/`, or `gt/`.** |
| `suite31_hw_manifest.json` | **45** | Companion (append-only via verified scripts) | Exact 31 frozen printed pieces (identical order) + 14 held-out real handwritten manuscripts (`hw/`). |
| `suite31_hw_only_manifest.json` | **14** | Companion (HW slice only) | Fast evaluation of the 14 held-out real handwritten manuscripts only. |

- **Pinned Frozen SHA-256 (`suite31_manifest.json`):**
  `b58b4a36b70ddf553cc2bbb63396868971a6284a21d5813d6b11891fc8a7b3ac`
- Every evaluation report written by `tmp-train/mvd/eval_uni_suite31.py` (or legacy `eval_sys_gate.py`) records `suite31_manifest_sha256` and `test_pages_touched: 0` (confirming sealed `gate20/test-8` was untouched).

---

## 2. Exact Stratum Breakdown (45 Pieces)

Never pool `clean + photo` or `typeset + hw` into a single headline metric. `eval_uni_suite31.py` tags every piece with `stratum` and emits clean and photo metrics strictly separated:

| Stratum Key | Count | Source & License | Notes |
| :--- | :---: | :--- | :--- |
| `typeset` | **31** | Frozen `suite31_manifest.json` (Sheetly benchmark bundle) | 1–5+ staves: monophonic folk/repeats, lead sheet, piano (classical/romantic/ragtime/atonal), Lieder/aria/choral, string quartets, renaissance 5-voice. Head-to-head comparable to Audiveris (`0.884` clean / `0.504` photo) and Sheetly (`0.974` clean / `0.973` photo). |
| `hw_landscape` | **5** | IMSLP Public Domain holographs + OpenScore `CC0-1.0` | Landscape string quartet manuscripts (`hw-beethoven-op135`, `hw-mozart-k464`, `hw-mozart-k387`, `hw-mozart-k421`, `hw-schubert-d810`). |
| `hw_portrait_debussy` | **4** | `HugoSchtr/debussy-omr` (BnF Gallica), `CC-BY-4.0` annotations + **BnF Gallica non-commercial ToS** scans | Portrait piano manuscripts (`hw-debussy-vetement-du-blesse`, `hw-debussy-berceuse-heroique`, `hw-debussy-la-plus-que-lente`, `hw-debussy-lindaraja`). **Internal evaluation only; excluded from commercial training and commercial redistribution** (replaced in NorthStar v0.3 by permissive-only HWM). |
| `hw_portrait_pdm` | **5** | SBB Berlin `PDM 1.0` + OpenScore Lieder `CC0-1.0` | Commercial-safe portrait Lieder manuscripts, zero Gallica caveat (`hw-hensel-morgengruss-d-b`, `hw-mendelssohn-herbstlied-d-b`, `hw-beethoven-das-blumchen-wunderhold-d-b`, `hw-cornelius-botschaft-d-b`, `hw-hensel-im-herbste-d-b`). |
| `hw_all` | **14** | Union of all 3 handwritten sub-strata | Always reported alongside the 3 individual HW sub-strata. |

All 14 handwritten pieces have non-NC annotations (`Public Domain` / `PDM 1.0` / `CC0-1.0` / `CC-BY-4.0`) and are **work-level disjoint** from all training corpora (`D:/tmp/real-hw-corpus/`, `D:/tmp/real-hw-train-debussy/`, `D:/tmp/unlabeled-10k-real/`). **BnF Gallica caveat:** the 4 `hw_portrait_debussy` scans (`HugoSchtr/debussy-omr`) remain subject to BnF Gallica's non-commercial ToS and are therefore restricted to **internal evaluation only** (excluded from commercial training and commercial redistribution; replaced in NorthStar v0.3 by permissive-only HWM).

---

## 3. Scoring Contract & Comparability Rules

1. **Strict-F1 (`eval-harness strict-f1` vs. `strict-xml`):**
   - `eval_uni_suite31.py` scores full-page Strict-F1 via `eval-harness strict-f1` on note-list JSON (`assembly-serialize import` for GT vs. `assembly-serialize bekern-decode` for hypothesis): a note matches iff MIDI pitch is exact, onset-in-bar matches within ±1/16 beat, and duration matches within ±1/16 beat (LCS alignment, rests unscored).
   - **Comparability caveat (documented honestly):** `eval-harness strict-xml` is the exact MusicXML-vs-MusicXML port of the Sheetly reference scorer (including measure-local onset handling for pickup/anacrusis bars), whereas `strict-f1` computes onset-in-bar modulo a uniform bar grid. On pickup pieces (`fiddle-strathspey`, `oneills-tune`, `mozart-k458-1`, `schumann-dichterliebe-2`, `aloha-oe`), `strict-f1` can be slightly harsher than `strict-xml` if an anacrusis shifts bar phase; for final head-to-head publication tables vs. Sheetly/Audiveris, confirm MusicXML pairs with `eval-harness strict-xml` and `eval-harness suite-summary`.
2. **Notation-F1 (`eval-harness notation-f1` — Replacement Ruler):**
   - Spelling-exact (`B# != C`), pricing staff, voice, rests, tuplets, grace notes, dynamics/hairpins, and mid-stream clef/key/time changes.
   - Both reference (`gt-p1-*.musicxml` via `assembly-serialize bekern --measures 1..999999`) and stitched hypothesis route through `bekern2musicxml` so both sides share one voice/staff numbering scheme.
3. **SER, Proxy Fixes/Page, and OMR-NED:**
   - **SER:** `assembly-serialize ser` (note-list edit distance / `ref_len`).
   - **Proxy Fixes/Page:** `(ref_len - matches) + (hyp_len - matches)` from `strict-f1`. Reported as median per stratum; proxy until measure-atomic `eval-harness fixes-estimate` is run on a top-K lattice.
   - **OMR-NED:** Scored offline via pinned `musicdiff` and attached via `eval-harness suite-summary` (`missing = 1.0` for no-output pieces).
4. **Zero-Exclusion / Denominator Rule:**
   - Every piece in the manifest stays in the denominator (`n_scored == n_pieces`).
   - Blind detection misses (`blind-miss` / `staff-unet-miss`) and `bekern-decode` failures score **`f1 = 0.0`, `ser = 1.0`, `notation_f1 = 0.0`**, and are **never dropped** from means.
5. **Required Reported Columns:**
   - Clean and Photo **Strict-F1 mean**, **Notation-F1 mean**, **SER mean**, **Fixes/page median**, **blind detection rate** (`blind_photo_detected_rate`), `n_scored / n_pieces`, `test_pages_touched == 0`, and `suite31_manifest_sha256` — broken down by `typeset` (31), `hw_all` (14), `hw_landscape` (5), `hw_portrait_debussy` (4), and `hw_portrait_pdm` (5).

---

## 4. Anti-Overfitting & Eval Hygiene Discipline

- **Full-Page End-to-End Inference:** Always evaluate end-to-end `UniOMR` (`eval_uni_suite31.py`) without GT `s_ref`, scaled-clean box fallbacks, or `--use-manifest-boxes`. (Legacy 2-stage `eval_sys_gate.py --staff-unet-ckpt` is retired.)
- **Zero Piece-Specific Heuristics:** Never add printed-score image heuristics (e.g., left-barline rules, comb-snaps tuned on Suite31) or post-decode grammar patches.
- **Uncapped Decode Length:** Pass `--max-len 768` for 768-token checkpoints (e.g., `exp2B` and later). Both `measure_decode` (`beam_search`) and `trim_max_len_repeat_loop` honor `--max-len` without silently clamping at 564.
- **Cross-Check `gate20/sys-dev`:** For milestone evaluations, run without `--suite31-only` so `gate20/sys-dev` (clean + degraded) is scored alongside `suite31`, while keeping `gate20/test-8` strictly sealed (`test_pages_touched == 0`).
- **No Training Leakage:** Zero `suite31` or `suite31_hw` works may ever enter any labeled or unlabeled training pool.

---

## 5. Exact Evaluation Commands (PowerShell, Repo Root)

### Full 45-Piece `suite31_hw` (`90` Pages, Active `UniOMR` Evaluator)
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
    --ckpt <UNIOMR_CKPT.pt> `
    --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
    --use-grammar --use-mtp-spec --suppress-early-eos --no-cudnn --bf16 `
    --out D:\tmp\uni-omr-suite31-ood\<RUN_NAME>\report.json
```

### Frozen 31-Piece Printed `suite31` Only (Fast Check)
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
    --ckpt <UNIOMR_CKPT.pt> `
    --manifest data-gen/score-corpus/suite31/suite31_manifest.json `
    --use-grammar --use-mtp-spec --suppress-early-eos --no-cudnn --bf16 `
    --out D:\tmp\uni-omr-suite31-ood\<RUN_NAME>_s31\report.json
```

### 14-Piece Real Handwritten Slice Only (`suite31_hw_only_manifest.json`)
```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
    --ckpt <UNIOMR_CKPT.pt> `
    --manifest data-gen/score-corpus/suite31/suite31_hw_only_manifest.json `
    --use-grammar --use-mtp-spec --suppress-early-eos --no-cudnn --bf16 `
    --out D:\tmp\uni-omr-suite31-ood\<RUN_NAME>_hw14\report.json
```

### Protocol Hygiene Verification (CPU-Only)
```powershell
$env:CUDA_VISIBLE_DEVICES=""; .\.venv\Scripts\python.exe -m unittest tmp-train/mvd/test_suite31_protocol.py -v
```
