# PLAN — `EXP-V3-06`: Bar-Level Verifier-Triggered `past_kvs` Rewind + Per-Measure Visual-KL

- **Experiment ID:** `2026-12-06T13-30-exp-v3-06-bar-kv-rewind-backtracking`
- **Status:** `PLANNED (QUEUED)`
- **Baseline Commit SHA:** `5607901` (`master`)
- **DAG:** `depends_on: []` (highest-priority `0-CU` local RTX 4080 SUPER job right after `EXP-L5c` / `EXP-L6b` evals)

---

## 1. Platform Chosen & Rationale

- **Platform:** **Local RTX 4080 SUPER (16 GB, BF16, `--no-cudnn`, NCHW)** — **`0 CU` cloud cost**.
- **Rationale:** Pure inference-time decoding algorithm (`0` training steps, `0` extra parameters). Running locally on the RTX 4080 SUPER gives exact wall-clock median/p95 latency measurements on our production Windows GPU with zero cloud queue/burn.
- **Estimated Wall-Clock:**
  - Implementation + CPU unit tests (`pytest`): `~30–45 min`
  - Pilot latency/trigger calibration on `suite31_hw` (`90p`): `~8–10 min` per checkpoint
  - Full A/B on `NorthStar v0.3` (`261p`) + `suite31_hw` (`90p`) for both `iter26b_s2 4k` and `EXP-L6-Unified 400`: `~70–90 min` total (`~35–45 min` per checkpoint, assuming `<= +10%` overhead over ~30 min greedy baseline).
- **Windows GPU Guardrails (MANDATORY):**
  - Always pass `--no-cudnn` and omit `--channels-last` (avoids cuDNN 9.10 33.3× variable-`(H, W)` slowdown).
  - Launch with `.\.venv\Scripts\python.exe -u` (unbuffered logs) and keep peak VRAM `< 13.8 GB` (Windows WDDM swap limit).
  - Keep `TMP`/`TEMP` on `D:\tmp\`.

---

## 2. Identifiers for Follow-Up Queries

- **Local Workspace:** `C:\Users\grego\projects\sheet-music-converter`
- **Local Output Directories:**
  - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_iter26b_4k\` (`preds/`, `report.json`, `per_page.json`, `timing_rewind.json`)
  - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_l6_unified_400\` (`preds/`, `report.json`, `per_page.json`, `timing_rewind.json`)
  - `D:\tmp\uni-omr-suite31-ood\exp_v3_06_iter26b_4k\` (`report.json`, `rewind_telemetry.json`)
  - `D:\tmp\uni-omr-suite31-ood\exp_v3_06_l6_unified_400\` (`report.json`, `rewind_telemetry.json`)
- **Local Task ID / Log Path:** *(Record `taskId` and log path here upon launch.)*
- **Hugging Face Archive (`gregoreesmaa/sheet-music-converter-omr`):**
  - `runs/2026-12-06T13-30-exp-v3-06-bar-kv-rewind-backtracking.json`
  - `evals/exp_v3_06_iter26b_4k_northstar_v03.json`
  - `evals/exp_v3_06_iter26b_4k_suite31_hw.json`
  - `evals/exp_v3_06_l6_unified_400_northstar_v03.json`
  - `evals/exp_v3_06_l6_unified_400_suite31_hw.json`

---

## 3. Required Checkpoints & Eval Data

### Frozen Checkpoints (Inference-Only, `0` Training Data)
| Arm | Checkpoint Path (Local) | HF Mirror | Greedy Baseline (`NS v0.3` / `suite31_hw`) |
|---|---|---|---|
| **Base-A (`iter26b_s2 4k` EMA)** | `D:\tmp\iter26b-milestones\step_004000_ema.pt` | `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` | `NS 54.17`, `M_geom 70.58`, `CDR 80.12`, `RWP 80.07`, `HWM 43.16`, `24/24 NC PASS`; `suite31_hw` `PR 0.9422/0.9422`, `HW11v 0.5504/0.4917` |
| **Base-B (`EXP-L6-Unified 400` EMA)** | `D:\tmp\exp-l6-unified-milestones\step_000400_ema.pt` | `checkpoints/exp_l6_unified_10k/milestones/step_000400_ema.pt` | `NS 55.75`, `Tier-W 65.58`, `M_geom 69.00`, `CFR_HWM 20.00%`, `24/24 NC PASS`; `suite31_hw` `PR 0.9342/0.9360`, `HW11v 0.5357/0.4493` |

### Benchmarks (Strict Repo Standard — No v0.2, No Legacy 31-Piece Manifest)
1. **OMR-NorthStar v0.3 (`261` pages, `24/24` NC, `--no-strict-validate` on `dev-v1`):**
   - Evaluated via `tmp-train/mvd/eval_uni_northstar_infer.py` + `tmp-train/mvd/eval_northstar_runner.py` (`rust_pages == 261` mandatory assertion).
2. **`suite31_hw` (`45` pieces = `31` printed + `14` real HW, `clean` + `photo` = `90` pages via `suite31_hw_manifest.json`):**
   - Evaluated via `tmp-train/mvd/eval_uni_suite31.py`.
- **License Confirmation:** Inference-only on existing benchmark packs; zero new training datasets or `CC-BY-NC` data touched.

---

## 4. Technical Design & Code Integration Points

### Codebase Anchors Inspected (at `5607901`)
- **`tmp-train/mvd/uni_omr_v2.py`:**
  - `UniOMRv2.generate()` (`L5442–L5550`): KV-cached GQA greedy loop using `past_kvs = self.precompute_cross_kv(mem, coord_feat=coord_feat)` and `_decode_tokens_impl(..., past_kvs=past_kvs, use_cache=True)`, plus dual-head Layer-3 UTF-8 text spans (`_decode_utf8_text_span`, `pending_close`, `text_mode_gate`).
  - `UniOMRv2._slice_music_prefix_kvs(past_kvs, b, end_pos)` (`L5233–L5263`): **already exists** and performs O(1) prefix slicing of `self_banks` to `[:end_pos]` while preserving precomputed `cross_banks` (supports both dict-backed and tuple-list KV formats).
- **`tmp-train/mvd/bekern_full.py`:**
  - `BekernFullGrammarState` (`L1076+`): incremental FSA wrapping `grammar.PrefixState` (`vcurs`, `tsig`, `staves_in_bar`, `opened`, `has_open_tuplet()`, `cycle_forbidden()`) with Layer-3 text-span pause and per-staff slur/hairpin parity.
- **`tmp-train/mvd/eval_uni_suite31.py`:**
  - `_beam_repair_measure()` (`L584–L743`): legacy v1 single-measure beam repair (`score = raw_lp - meter_w * meter_err - voice_w * voice_err`, `max_lp_drop=2.0`, exact branch-and-bound early stop).
  - `generate_conf_gated_ilms()` (`L1315–L1567`): lazy blank-memory KV catch-up (`mem_blank`, `past_ref`, `ref_synced_len`) that only advances the blank-image decoder branch on demand in parallel chunks.

### Exact Algorithm to Implement (`--bar-kv-rewind`)
1. **Anchor Snapshot at Every `bar` / `<sys>` Boundary (O(1) Overhead):**
   - Maintain a lightweight `BarAnchor` struct updated on `<bos>`, `<sys>`, and every closed `bar` token (outside Layer-3 text spans):
     - `kv_len`: current `self_banks` sequence length
     - `out_len`: current `out_ids` length
     - `grammar_state_copy`: deep copy of `BekernFullGrammarState`
     - `guard_state_copy`: snapshot of `DecodeGuardState` (if active)
     - `text_span_count`: `len(text_spans)` (so rewound Layer-3 spans are cleanly discarded)
     - `prev_bar_staves`: expected staff count in current system; `prev_clef_register`: median MIDI register per staff in previous bar
2. **Dual Backtrack Trigger Evaluated at Bar Close (or `max_bar_toks` Overflow):**
   - **Trigger A — Structural Invariant Violation (O(1) CPU):**
     - Meter overflow/underfill (`meter_err > 0.0`, skipping legitimate `<pickup>`/anacrusis first bars and explicit partial final bars), OR
     - Within-system staff-count mismatch (`staves_in_bar != expected_sys_staves` when `expected_sys_staves` is established on bar 1 of the system), OR
     - Extreme clef-relative register jump (`|median_pitch(bar) - median_pitch(prev_bar)| >= 24` semitones on same staff without an intervening clef change).
   - **Trigger B — Silent Hallucination via Per-Measure Visual-KL (`D_KL(p(·|img) || p(·|blank))`):**
     - Only evaluated on suspicious high-confidence bars (e.g., mean token prob `>= 0.90` on a non-rest bar with `>= 4` note/pitch tokens, OR when a bar repeats the previous bar's pitch contour verbatim) to keep blank-LM calls rare.
     - Lazily catch up `past_ref` over `[ref_synced_len : bar_end]` in one parallel chunk forward against cached `mem_blank` (encoded once per page on first Trigger-B check, NOT upfront).
     - Compute mean per-note-token `D_KL(p(·|img) || p(·|blank))`; trigger if `mean_kl < kl_thr` (initial grid: `kl_thr = 0.35` nats; ablate `Trigger A only` vs `Trigger A + B` on `suite31_hw` first!).
3. **Local `past_kvs` Rewind + `k=4` Remaining-Beat-Constrained Beam:**
   - Guardrails: max **`3` rewinds per page** (`--rewind-max-per-page 3`), max **`64` tokens per bar beam** (`--rewind-max-bar-toks 64`), zero rewind on `<bos>`/header/text-spans.
   - Slice `past_kvs` back to `anchor.kv_len` via `model._slice_music_prefix_kvs(past_kvs, 0, anchor.kv_len)`, truncate `out_ids[:anchor.out_len]` and `text_spans[:anchor.text_span_count]`, and restore `grammar_state` + `guard_state`.
   - Run a deterministic `k=4` beam starting from `anchor.trigger_id` (`bar`/`<sys>`) using `UniOMRv2._decode_tokens_impl` (batched across `k <= 4` beams with dict-backed `self_banks` reordering and shared `cross_banks`):
     - **Failed-Prefix Ban:** Mask the exact failed greedy bar sequence (specifically, at the first divergence point or full failed-bar prefix trie) so the beam must explore distinct valid continuations while keeping the failed greedy bar as the fallback reference score.
     - **Remaining-Beat Constraint:** Prune any duration token that would push `vcur > tsig + 1e-4` when `tsig` is active (hard remaining-beat feasibility), and score closed bars by `raw_lp - 6.0 * meter_err - 4.0 * voice_err - 3.0 * staff_err` (with `max_lp_drop = 2.5` guardrail so we never accept an implausible garbage bar just to satisfy meter).
   - **Accept / Fallback Rule:** Accept the winning beam bar **only if** it strictly resolves the invariant violation (or raises Visual-KL above `kl_thr` for Trigger B) within `max_lp_drop`; otherwise keep the original greedy bar (zero regression fallback).
4. **Unit Tests (CPU, Mandatory Before GPU Run):**
   - Add `tmp-train/mvd/test_bar_kv_rewind.py` verifying:
     1. Exact bit-identical output when no bar triggers (`0` drift vs `UniOMRv2.generate()`).
     2. Exact `past_kvs` bit-parity after `_slice_music_prefix_kvs` rewind vs fresh prefill from `<bos>`.
     3. Synthetic meter-overflow bar triggers rewind, bans failed argmax prefix, and selects valid `k=4` bar.
     4. Layer-3 `text_spans` count & `pending_close` stay synchronized across a rewind.
     5. `max_rewinds_per_page` hard cap and `24/24` blank/NC page safety (`0` triggers on empty pages).

---

## 5. Exact Launch Commands & Hyperparameters

### Step 0 — CPU Unit Tests (Mandatory Gate Before GPU Eval)
```powershell
.\.venv\Scripts\python.exe -m pytest tmp-train\mvd\test_bar_kv_rewind.py -v
```

### Step 1 — Pilot Calibration on `suite31_hw` (`90p`, Trigger A vs Trigger A+B)
```powershell
# Arm A1: iter26b_s2 4k EMA — Trigger A (structural invariants only)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --ckpt D:\tmp\iter26b-milestones\step_004000_ema.pt `
  --manifest suite31_hw_manifest.json `
  --no-cudnn --bar-kv-rewind --rewind-beam-k 4 --rewind-max-per-page 3 --rewind-max-bar-toks 64 `
  --rewind-visual-kl-thr 0.0 `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_v3_06_iter26b_4k_struct_only

# Arm A2: iter26b_s2 4k EMA — Trigger A + B (structural + per-measure Visual-KL < 0.35)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --ckpt D:\tmp\iter26b-milestones\step_004000_ema.pt `
  --manifest suite31_hw_manifest.json `
  --no-cudnn --bar-kv-rewind --rewind-beam-k 4 --rewind-max-per-page 3 --rewind-max-bar-toks 64 `
  --rewind-visual-kl-thr 0.35 `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_v3_06_iter26b_4k
```

### Step 2 — Full NorthStar v0.3 (`261p`, `24/24` NC) + `suite31_hw` (`90p`) on Both Frozen Checkpoints
*(Use winning trigger config from Step 1; resume-safe per-page prediction cache.)*
```powershell
# 1) iter26b_s2 4k EMA — NorthStar v0.3 inference + scoring
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_northstar_infer.py `
  --ckpt D:\tmp\iter26b-milestones\step_004000_ema.pt `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_iter26b_4k\preds `
  --timing-json D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_iter26b_4k\timing_rewind.json `
  --no-cudnn --bar-kv-rewind --rewind-beam-k 4 --rewind-max-per-page 3 --rewind-max-bar-toks 64 `
  --rewind-visual-kl-thr 0.35 --resume

.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --pred-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_iter26b_4k\preds `
  --system-name exp_v3_06_iter26b_4k `
  --out D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_iter26b_4k\report.json `
  --per-page-out D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_iter26b_4k\per_page.json `
  --timing-json D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_iter26b_4k\timing_rewind.json `
  --no-strict-validate

# 2) EXP-L6-Unified 400 EMA — NorthStar v0.3 + suite31_hw
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_northstar_infer.py `
  --ckpt D:\tmp\exp-l6-unified-milestones\step_000400_ema.pt `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_l6_unified_400\preds `
  --timing-json D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_l6_unified_400\timing_rewind.json `
  --no-cudnn --bar-kv-rewind --rewind-beam-k 4 --rewind-max-per-page 3 --rewind-max-bar-toks 64 `
  --rewind-visual-kl-thr 0.35 --resume

.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --pred-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_l6_unified_400\preds `
  --system-name exp_v3_06_l6_unified_400 `
  --out D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_l6_unified_400\report.json `
  --per-page-out D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_l6_unified_400\per_page.json `
  --timing-json D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_l6_unified_400\timing_rewind.json `
  --no-strict-validate

.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --ckpt D:\tmp\exp-l6-unified-milestones\step_000400_ema.pt `
  --manifest suite31_hw_manifest.json `
  --no-cudnn --bar-kv-rewind --rewind-beam-k 4 --rewind-max-per-page 3 --rewind-max-bar-toks 64 `
  --rewind-visual-kl-thr 0.35 `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_v3_06_l6_unified_400
```

---

## 6. Checkpointing, Resume & Early Health Check Plan

- **Resume-Safe Inference (`--resume`):** `eval_uni_northstar_infer.py` writes each page's `.musicxml`/`.bekern` + per-page timing/telemetry row atomically (`*.tmp` → `os.replace`) into `D:\tmp\northstar-eval-runs-v0.3\exp_v3_06_*\preds\`. If interrupted, re-running the exact `--resume` command skips completed pages with zero lost work.
- **Early Health & Latency Kill Check (at `25 / 261` pages, ~3–5 min in):**
  - Verify `nvidia-smi` VRAM `< 13.8 GB`, zero NaNs/crashes, `rust_pages == pages_done`, and check running `median_latency_overhead` + `trigger_rate`.
  - **Early Kill Guard:** If `median_latency_overhead > +25%` at page 30 (like `EXP-INF-04`'s `+73%`), abort immediately, diagnose which trigger is firing too often, and tighten thresholds before burning full 261p wall-clock.
- **Post-Run HF Sync:** Upload final `report.json`, `per_page.json`, `timing_rewind.json`, and `suite31_hw` `report.json` to `gregoreesmaa/sheet-music-converter-omr` under `evals/`.

---

## 7. Evaluation Gate & Hard Decision Tree

### Required Telemetry Logged on Every Run
- **Accuracy:** `NS v0.3`, `Tier-W`, `M_geom`, `CDR`, `RWP`, `ALS`, `HWM`, `CFR_HWM`, `24/24 NC PASS` (`NMHR == 0.0%`), `rust_pages == 261`, `0/0` trunc/no_eos; `suite31_hw` `PR_clean/photo`, `HW11_valid_clean/photo`, `HW14_clean/photo`, `All42_valid`.
- **Rewind Telemetry:** `pages_triggered_frac`, `bars_triggered_per_page`, `trigger_breakdown` (`meter`, `staff`, `register`, `visual_kl`), `accepted_rewinds`, **triggered-bar win rate** (fraction of triggered pages/bars where rewound bar strictly improves MusicXML F1/verifier score over greedy), `median_latency_overhead`, and `p95_latency_overhead`.

### Hard Decision Tree
| Verdict | Exact Quantitative Condition | Mandatory Action |
|---|---|---|
| **`PROMOTE`** | **`NS >= +1.0`** OR **`CFR_HWM <= -5.0 pp`** (or **`HW11_valid >= +1.5 pp`**) **AND** `median_latency_overhead <= +10%` **AND** `24/24 NC PASS` (`rust_pages == 261`) | Immediately wire `--bar-kv-rewind` into default PyTorch inference (`eval_uni_northstar_infer.py`, `eval_uni_suite31.py`) and WebUI server inference, run full test suite, commit & push. |
| **`ITERATE`** | High trigger precision (**`>= 60%` wins on triggered bars**) **BUT** `median_latency_overhead > +10%` (or Visual-KL branch adds latency without net gain) | Tighten trigger threshold (`kl_thr`, higher `conf_hi`, or disable Visual-KL branch / cap `max_rewinds_per_page` to `<= 2–3` / `k=3`) and immediately queue `EXP-V3-06b` (`depends_on: ["2026-12-06T13-30-exp-v3-06-bar-kv-rewind-backtracking"]`). |
| **`DISCARD`** | Triggered-bar win rate **`< 30%`** **OR** **`NS <= baseline`** (on both checkpoints) **OR** **`median_latency_overhead > +20%`** even after `max_rewinds=3` cap | Close cleanly in `OUTCOME.md`, do NOT wire into default inference, keep greedy `pass1` default, and log root cause alongside `EXP-INF-04`. |
