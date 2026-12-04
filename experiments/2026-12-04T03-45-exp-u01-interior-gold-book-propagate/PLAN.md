# PLAN — EXP-U01: Full-Score Interior Shingle Retrieval + Book-Propagate + Partial-GOLD (`2026-12-04T03-45-exp-u01-interior-gold-book-propagate`)

- **Experiment ID:** `EXP-U01` (`2026-12-04T03-45-exp-u01-interior-gold-book-propagate`)
- **Tier:** Tier 1 — Zero Label-Poisoning Risk (**READY NOW**)
- **Status:** `PLANNED (READY)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** `mega_corpus_200gb` (`15 GB` commercial-allowlist digital scores + `185 GB` unlabeled archival HW manuscripts)

## 1. Hypothesis & Mechanism

Current real-HW GOLD harvesting (`harvest_gold_v2.py` + PAE incipit matching) only captures opening pages (`c01`) and yields `< 200` full pages. **EXP-U01** unlocks interior manuscript pages with **zero neural pseudo-labeling risk** via three deterministic CPU stages:
1. **Full-Score Interior Shingle Retrieval:** Index all commercial-allowlist digital scores (`15 GB` MusicXML/MSCX/MEI) using **clefless pitch-interval 5-grams + rhythm-ratio 4-grams**; match extracted manuscript blobs/peaks via **Hough voting (`> 15σ` peak prominence)** to locate exact interior `[work, m_start, m_end)` spans.
2. **100% Model-Free Verovio Stage-3 Slicing:** Render candidate `[m_start, m_end)` spans via Verovio and verify visual canvas/staff-count + barline x-sync alignment (`modelfree_slicer.py` + `.agents/skills/hw-gold-harvest/SKILL.md` gates; zero neural OMR in the alignment loop).
3. **Book-Propagate Folio Continuity & Partial-GOLD Smith-Waterman:** Once any folio $k$ of a multi-page manuscript locks at `> 15σ`, propagate bounded measure windows sequentially to folios $k \pm 1, k \pm 2, \dots$; for folios where only a subset of systems align cleanly (e.g., marginalia, torn corners, title headers), emit **Partial-GOLD** system-masked targets via **Smith-Waterman system alignment** (`tgt_out = pad_id` on unaligned systems).

**Expected Impact:** `1,500–3,000+` verified real-HW GOLD pages (`0%` label noise, `100%` exact `bekern --full`), projecting **`+6–12 pp` HW F1** across `iter24+`.

## 2. Platform Chosen & Rationale

- **Platform:** **100% Local CPU** (Ryzen 7 7800X3D, 16 threads, 64 GB RAM) + optional Kaggle CPU parallel worker shards (`0` GPU burn).
- **Estimated Wall-Clock & Cost:** `~4–8 h` local CPU for shingle index build + first `20k`-folio sweep (`$0`, `0 CU`).

## 3. Identifiers for Follow-Up Queries

- **Local Work Dir:** `D:\tmp\exp-u01-interior-gold\`
- **Local Shingle Index:** `D:\tmp\exp-u01-interior-gold\shingle_index.sqlite` (or `.npz` inverted index)
- **Local Output Manifest:** `D:\tmp\exp-u01-interior-gold\exp_u01_gold_manifest.jsonl`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u01-interior-gold-book-propagate.json`
  - Dataset shards: `datasets/exp_u01/exp_u01_interior_gold_shard_*.tar`
  - QA report: `evals/2026-12-04T03-45-exp-u01-interior-gold-book-propagate_qa.json`

## 4. Required Data & License Compliance

- **Digital Score Index (`15 GB`):** Commercial-allowlist digital scores in `mega_corpus_200gb` (OpenScore, PDM-1.0, CC0, MIT/BSD/Apache; **ZERO** `CC-BY-NC`, **ZERO** `openewld` life+70, **ZERO** `suite31`/`gate20`/`NorthStar` eval works — strict SHA/title/RISM-ID exclusion list).
- **Unlabeled HW Pool (`185 GB`):** Commercial-allowlist RISM/IIIF PDM-1.0/CC0 manuscripts (`D:\tmp\unlabeled-10k-real\rism_hw` + `mega_corpus_200gb` HW archives; **ZERO** quarantined BnF Gallica / `debussy-omr` / `cvc-muscima`).
- **`VARIANCE.md` Compliance:** Record per-row provenance (`source_archive`, `era_bucket`, `dpi_bucket`, `staff_count`, `hough_sigma`, `alignment_mode={full_gold,book_prop,partial_sw}`) and verify `19c–21c` era floors + `0` eval overlap before merging into any training manifest.

## 5. Exact Launch Command & Hyperparameters

```powershell
# Step 1: Build clefless pitch-interval 5-gram + rhythm-ratio 4-gram index (100% CPU)
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u01_interior_gold.py build-index `
  --digital-root D:\tmp\mega_corpus_200gb\digital `
  --exclude-eval-manifests data-gen/score-corpus/suite31/suite31_hw_manifest.json data-gen/score-corpus/gate20/exclusion.json `
  --out-index D:\tmp\exp-u01-interior-gold\shingle_index.npz

# Step 2: Hough retrieval (>15 sigma) + Book-Propagate + Verovio Stage-3 slicing + Partial-GOLD SW
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u01_interior_gold.py harvest `
  --index D:\tmp\exp-u01-interior-gold\shingle_index.npz `
  --hw-root D:\tmp\mega_corpus_200gb\unlabeled_hw `
  --out-dir D:\tmp\exp-u01-interior-gold\promoted `
  --hough-sigma-min 15.0 `
  --decoy-z-min 2.5 `
  --book-propagate-max-gap 3 `
  --partial-sw-min-sys-ratio 0.60 `
  --workers 12 `
  --save-every-minutes 5.0
```

## 6. 5-Minute Checkpointing & Resume Plan

- Every `5.0 min` (and per-manuscript completion), append verified folio rows atomically (`*.tmp` → `os.replace`) to `D:\tmp\exp-u01-interior-gold\promoted\.harvest_state.jsonl` and sync completed `500`-page `.tar` shards to HF `datasets/exp_u01/`.
- **Resume command:** Re-run Step 2 with `--resume` (skips already-recorded `(archive_id, folio_id)` pairs deterministically).

## 7. Evaluation Gate & Decision Tree

- **Pre-Merge QA Gate (`.agents/skills/hw-gold-harvest/SKILL.md`):**
  - `0` eval-set leakage (exact title/composer/RISM-ID + perceptual hash check against `suite31_hw` & `NorthStar`).
  - `>= 98%` precision on a blind 50-page eyeball QA audit (visual overlay of Verovio-rendered GOLD vs manuscript image) and `100%` `mscz-rs bekern --full` round-trip validity (`0` OOV).
- **PROMOTE:** Yield `>= 1,000` verified real-HW GOLD pages passing `>= 98%` eyeball QA → upload shards to HF `datasets/exp_u01/` and merge into `iter24` training manifest (`VARIANCE.md` checked).
- **ITERATE:** Yield `200–999` pages OR eyeball precision `90–97.9%` → tighten Hough prominence / Stage-3 barline x-sync threshold (`sigma >= 18`, `decoy_z >= 3.0`), add missing composers to digital index, and re-sweep.
- **DISCARD:** Yield `< 200` pages after full sweep OR eyeball precision `< 90%` after threshold tuning → archive index and rely on `EXP-U02` + `EXP-U04` for zero-noise HW scaling.
