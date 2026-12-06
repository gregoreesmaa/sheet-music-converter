# PLAN — `2026-12-06T13-36-exp-arch-v3-3-multipage-prev-state` (`Arch-V3-3`)

- **Status:** `PLANNED (QUEUED)`
- **DAG:** `depends_on: []` *(Eligible on next free Colab A100 slot once `<schema:full>` `format_prev_state_prefix` unit tests pass on CPU)*
- **Baseline Git SHA:** `5f5ba4d` (`master`)
- **Standard Benchmark Protocol (STRICT):**
  - **Work-Level Multi-Page Continuity Panel** (9-page `Partituur.pdf` + held-out PD multi-page orchestral/chamber/choral works).
  - **Single-Page Non-Regression:** `suite31_hw` (`90p`, `suite31_hw_manifest.json`) + **OMR-NorthStar v0.3** (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`) ONLY. Assert `rust_pages == n_pages` (never Python fallback) and `0` missing NC files.

---

## 1. Platform Chosen & Rationale

| Stage | Platform | Precision & Guardrails | Est. Wall-Clock | Est. Cost | Rationale |
|---|---|---|---|---|---|
| **Pre-Flight (CPU Unit Tests + Perf Gate)** | **Local Workstation + Colab A100** | CPU pytest for `<schema:full>` prefix + 20-step perf gate (`optimize-training-perf`) | `~15 min` | `~1 CU` | Verify zero prefix/loss-mask bugs, `<schema:full>` grammar validity, `GPU util >= 85%`, `data-wait <= 15%`. |
| **3k-Step Warm-Start SFT Proxy** | **Google Colab A100 (40/80 GB)** | `BF16` native, CUTLASS/Flash SDPA, `--save-every-minutes 5.0`, HF sync every `10–15 min` | `~1.8–2.4 hrs` (`3,000` steps) | `~12–18 CU` | Multi-page conductor scores have long `<schema:full>` sequences (`2k–4k` tokens) + `~100–160`-token `<prev_state>` prefix; A100 40/80 GB avoids Windows WDDM 13.8 GB VRAM ceiling. |
| **Post-Run Evals (Work Continuity + `suite31_hw` + `NS v0.3`)** | **Local RTX 4080 SUPER (16 GB)** | `BF16`, `--no-cudnn` (NCHW, VRAM `< 13.8 GB`), `TMP`/`TEMP` on `D:\tmp` | `~25–35 min` | **`0 CU` ($0)** | Zero cloud burn for full `suite31_hw` (`90p`), `NorthStar v0.3` (`261p`), and multi-page stitched work eval. |

---

## 2. Identifiers for Follow-Up Queries

*(Populate live Colab session name / local `taskId` immediately upon launch and commit.)*

- **Google Colab A100 (Training):**
  - Colab CLI: `.\.venv\Scripts\colab.exe`
  - Session name: `exp-arch-v3-3-a100` *(TBD on launch)*
  - Remote workdir: `/content/out/exp_arch_v3_3/`
  - Local milestone mirror: `D:\tmp\exp-arch-v3-3-milestones\`
- **Local RTX 4080 SUPER (Eval):**
  - `taskId`: `TBD (populate on launch)`
  - Eval outputs:
    - `D:\tmp\multipage-eval-runs\exp_arch_v3_3_3k\report.json`
    - `D:\tmp\uni-omr-suite31-ood\exp_arch_v3_3_3k\report.json`
    - `D:\tmp\northstar-eval-runs-v0.3\exp_arch_v3_3_3k\report.json`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Ledger: `runs/2026-12-06T13-36-exp-arch-v3-3-multipage-prev-state.json`
  - Checkpoints: `checkpoints/exp_arch_v3_3_multipage_prev_state/` (`latest.pt`, `latest_ema.pt`, `milestones/step_001500_ema.pt`, `milestones/step_003000_ema.pt`)
  - Evals:
    - `evals/exp_arch_v3_3_3k_multipage_continuity.json`
    - `evals/exp_arch_v3_3_3k_suite31_hw.json`
    - `evals/exp_arch_v3_3_3k_northstar_v03.json`

---

## 3. Code Changes Scoped to This Experiment

### A. Completed Prerequisite (Already Landed & Verified)
- **`web/score_combiner.js` (`combineMusicXmlParts`):** Changed `maxMeasures`, trailing whole-measure rest `padCount`, and sequential logical measure numbering to align on `p.tail.logicalMeasures` instead of raw `p.measures.length`, and exposed `logicalMeasures` in `partSummaries`. Prevents over-padding and measure misalignment when combining parts that contain `<multiple-rest>` blocks.
- **`web/test_score_combiner.mjs`:** Added Test 6 verifying equal-length and longer-part `<multiple-rest>` alignment plus end-to-end `mscz_wasm.wasm` `.mscz` packing (`6/6` PASS).

### B. `<schema:full>` `<prev_state>` Extension (Implement & Unit-Test Before Launch)
1. **`tmp-train/mvd/data.py` (`extract_tail_state_full`, `_split_state_fields`, `_perturb_field`, `format_prev_state_prefix` lines `570-709`):**
   - Extend `extract_tail_state` / add `extract_schema_full_prev_state(page1_bekern, prev_page_bekern) -> List[str]` producing a compact, deterministic token list for `<schema:full>` pages:
     - **Page-1 Part-List Header:** Compact ordered part definitions from Page 1 (part index/ID, staff count per part, instrument/group marker, and base transposition token) so Page `p >= 2` always knows the full ensemble roster even when tacet staves are omitted from a system.
     - **Active Per-Staff State from Page `p - 1` Tail:** Active `(clef, key, time, transpose)` for each staff (delimited by `<sys>`), tracked across every system and measure on page `p - 1`.
     - **Open Cross-Page Spanners:** Open `tie-start <pitch> <dur>`, `slur-start`, `hairpin-cresc-start` / `hairpin-dim-start`, `bar-repeat-left`, and `<partial_bar>` if the final bar on page `p - 1` is incomplete.
   - Keep `format_prev_state_prefix(state_tokens, rng, empty_prob=0.25, corrupt_prob=0.20)` on the exact **3-way anti-exposure-bias schedule**:
     - **25% empty (`empty_prob=0.25`):** `["<prev_state>", "</prev_state>"]` (guarantees single-page / Page-1 inference parity).
     - **20% corrupt (`corrupt_prob=0.20`):** Drop or perturb 1 atomic field (part-list slot, clef, key, time, transpose, or open spanner) while preserving valid `<prev_state> ... </prev_state>` syntax and never corrupting `<schema:full>`.
     - **55% clean:** Exact ground-truth Page-1 part-list + Page `p - 1` tail state.
   - Enforce a hard prefix budget cap (`max_prev_state_tokens = 192`) so dense 20–30-part scores never starve decoder sequence budget (`max_len = 4096`).
2. **`tmp-train/mvd/train_uni_v2.py`:**
   - Group multi-page training rows by `(work_id, page_idx)` when loading manifests; for `page_idx >= 2`, synthesize the `<prev_state> ... </prev_state>` prefix from `(page_1_bekern, page_{p-1}_bekern)` via `format_prev_state_prefix(..., empty_prob=0.25, corrupt_prob=0.20)`.
   - For `page_idx == 1` or single-page works, emit `["<prev_state>", "</prev_state>"]` (or optional Page-1-only empty prefix) so the decoder sees `<prev_state>` uniformly across all rows.
   - **Teacher-Forcing Loss Masking:** Mask CE loss (`ignore_index = -100`) on `<prev_state> ... </prev_state>` prompt tokens so gradient updates supervise ONLY the target page's `<schema:full> ... <eos>` output conditioned on the prefix.
   - Preserve `--strict-schema-full` validation on the target body (stripping `<prev_state> ... </prev_state>` before checking `body[0] == "<schema:full>"`).
3. **`tmp-train/mvd/eval_multipage_continuity.py`:**
   - Sequential page-by-page decoder (`p = 1..N`): Page 1 decodes with `<prev_state> </prev_state>`, extracts its predicted part-list + tail state via `extract_schema_full_prev_state`, and feeds it as `<prev_state> ... </prev_state>` into Page `2`, chaining through Page `N`.
   - Computes work-level stitched continuity metrics:
     - **Part-Count Lock Rate (`PCLR`) & Max Part Drift (`|parts_p - parts_1|`)** — specifically verifying 9-page `Partituur.pdf` locks `15` parts across pages `2..9` instead of drifting `15 -> 25`.
     - **Cross-Page `(clef, key, time, transpose)` Continuity F1** and **Open-Spanner Closure Rate**.
     - **Stitched Full-Work Compilability:** `stitchBekernFullPages()` -> `assembly-serialize bekern2musicxml` -> `.mscz` (`rust_pages == n_pages`).

---

## 4. Required Training & Eval Data

- **Commercial License Confirmation:** 100% permissive commercial-clean datasets ONLY. **ZERO** `CC-BY-NC` (`cvc-muscima` excluded), **ZERO** BnF Gallica (`debussy-omr` eval-only), **ZERO** `openewld` EU-copyrighted rows, **ZERO** unsliced `rism-pdm-hw-intl` incipits.
- **Training Data (HF Private Hub `gregoreesmaa/sheet-music-converter-omr`):**
  - `iter25` base manifest (`25,453` rows, strict `variance_v4` EXIT 0) + `FontWave-Overnight-7k` (`7,000p`) + repaired `EXP-D14..D16` (`27,000` `v0.10.19+` `synth_hw`) + verified `Near-GOLD` (`+78` `real_hw_gold`, `+31` `pre_engraved`) + `Wave 12` (`+26` `pre_engraved` GOLD) + `Wave 10/11b` (`388` `real_hw_pseudo`).
  - Multi-page consecutive pairs `(page_{p-1}, page_p)` extracted deterministically from multi-page works within the commercial-clean pool (OpenScore Lieder/StringQuartets/Orchestra, PDMX-CC0 multi-page works, FontWave multi-page scores, and multi-page `synth_hw`), preserving `VARIANCE.md` era/DPI/photo-clean/`neg_control` quotas (`<=18c <= 45%`, `19c >= 20%`, `20c–21c >= 35%`, `65/35` photo/clean, `neg_control >= 5%`).
  - **Init Checkpoint (`--init-from`):** `checkpoints/iter26b_s2/milestones/step_006000_ema.pt` (Live WebUI Default, `NS v0.3 = 55.17`, `24/24 NC PASS`).
- **Evaluation Data (Frozen, Zero Train Overlap):**
  - **Multi-Page Work Continuity Panel:** 9-page `Partituur.pdf` (15-part conductor score) + held-out multi-page PD ensemble/orchestral/choral scores (`>= 5` works, `>= 30` total pages, verified `0` overlap with training manifests).
  - **Single-Page Non-Regression:** `suite31_hw` (`90p`, `suite31_hw_manifest.json`) + **OMR-NorthStar v0.3** (`261p`, `24/24` NC, `--no-strict-validate` on `dev-v1`).

---

## 5. Exact Launch Commands & Hyperparameters

### Step 0 — CPU Unit Tests (Mandatory Before Launch)
```powershell
# Verify deterministic multi-part combiner (already 6/6 PASS)
node --test web/test_score_combiner.mjs

# Verify <schema:full> prev_state extraction, 25/20/55 corruption, prefix budget cap, and loss masking
.\.venv\Scripts\python.exe -m pytest tmp-train\mvd\test_prev_state_schema_full.py -q
```

### Step 1 — Mandatory 20-Step Pre-Launch Perf Gate (Colab A100)
Activate `.agents/skills/optimize-training-perf/SKILL.md` and run a 20-step probe (`--max-steps 20`) verifying:
- `GPU util >= 85%`, `data-wait <= 15%`, peak VRAM `< 36 GB` on A100-40GB.
- Numerical/gradient Parity Gate: prefix-masked CE loss finite, zero NaN/Inf grads, `<schema:full>` first-token accuracy intact.
- Record measured `steps/s`, `samples/s`, `tokens/s`, and peak VRAM here before launching the full `3,000` steps.

### Step 2 — 3k-Step Warm-Start SFT Proxy (Colab A100)
```bash
python -u tmp-train/mvd/train_uni_v2.py \
  --init-from /content/ckpts/iter26b_s2_step_006000_ema.pt \
  --manifest /content/data/iter26_multipage_variance_v4_manifest.jsonl \
  --out-dir /content/out/exp_arch_v3_3 \
  --max-steps 3000 \
  --lr 3e-5 \
  --warmup-steps 200 \
  --bf16 \
  --strict-schema-full \
  --enable-prev-state-full \
  --prev-state-empty-prob 0.25 \
  --prev-state-corrupt-prob 0.20 \
  --prev-state-max-tokens 192 \
  --mask-prev-state-loss \
  --gpu-ema-decay 0.995 \
  --gpu-ema-every 1 \
  --save-every-minutes 5.0 \
  --milestone-every 1500 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-prefix checkpoints/exp_arch_v3_3_multipage_prev_state \
  --hf-sync-every-minutes 12.0
```

### Step 3 — Post-Run Evaluation (Local RTX 4080 SUPER, 0 CU)
Compare **both RAW and EMA** checkpoints at `step_001500` and `step_003000` (per `running-an-experiment` short-proxy EMA scrutiny rule):
```powershell
$env:TMP = "D:\tmp"; $env:TEMP = "D:\tmp"

# 1. Work-level stitched multi-page continuity eval (Partituur.pdf + held-out multi-page panel)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_multipage_continuity.py `
  --checkpoint D:\tmp\exp-arch-v3-3-milestones\step_003000_ema.pt `
  --out-dir D:\tmp\multipage-eval-runs\exp_arch_v3_3_3k `
  --no-cudnn --bf16 --max-mem-tokens 0 --use-prev-state

# 2. suite31_hw (90p, empty <prev_state> </prev_state>)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --checkpoint D:\tmp\exp-arch-v3-3-milestones\step_003000_ema.pt `
  --manifest D:\tmp\suite31_hw\suite31_hw_manifest.json `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_arch_v3_3_3k `
  --no-cudnn --bf16 --max-mem-tokens 0 --use-prev-state

# 3. OMR-NorthStar v0.3 (261p, 24/24 NC, empty <prev_state> </prev_state>)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --checkpoint D:\tmp\exp-arch-v3-3-milestones\step_003000_ema.pt `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_arch_v3_3_3k `
  --no-strict-validate --no-cudnn --bf16 --max-mem-tokens 0 --use-prev-state
```

---

## 6. 5-Minute Checkpointing & Remote HF Auto-Resume Plan (MANDATORY)

- **Local Atomic Checkpointing:** `--save-every-minutes 5.0` writes both raw (`latest.pt`) and EMA (`latest_ema.pt`) via atomic `*.tmp` -> `os.replace`, plus milestones at `step_001500` and `step_003000`.
- **Ephemeral-VM HF Sync & Auto-Resume (Colab A100):**
  - On startup, the launcher checks `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/exp_arch_v3_3_multipage_prev_state/` and automatically resumes from the latest saved step if present.
  - Every `12` minutes (and on `SIGTERM` / normal exit), rolling `latest.pt`, `latest_ema.pt`, optimizer/scheduler state, and `runs/2026-12-06T13-36-exp-arch-v3-3-multipage-prev-state.json` are synced to HF Private Hub so a Colab preemption loses at most `<= 12` minutes of GPU work.
- **Exact Resume Command (if preempted):**
  ```bash
  python -u tmp-train/mvd/train_uni_v2.py \
    --resume /content/out/exp_arch_v3_3/latest.pt \
    --manifest /content/data/iter26_multipage_variance_v4_manifest.jsonl \
    --out-dir /content/out/exp_arch_v3_3 \
    --max-steps 3000 --bf16 --strict-schema-full \
    --enable-prev-state-full --prev-state-empty-prob 0.25 --prev-state-corrupt-prob 0.20 \
    --prev-state-max-tokens 192 --mask-prev-state-loss --save-every-minutes 5.0 \
    --hf-repo gregoreesmaa/sheet-music-converter-omr \
    --hf-prefix checkpoints/exp_arch_v3_3_multipage_prev_state --hf-sync-every-minutes 12.0
  ```
- **Mandatory 3–5 Min Health Check-In:** At minute 3–5 post-launch, verify `BF16` active, finite loss, `<prev_state>` token counts within `<= 192`, `empty / corrupt / clean` empirical ratios near `25% / 20% / 55%`, and first 5-min checkpoint written cleanly.

---

## 7. Evaluation Gate & Decision Tree ("What We Do With the Result")

All decisions compare apples-to-apples against frozen `iter26b_s2 step_006000_ema.pt` (`NS v0.3 = 55.17`, `24/24 NC PASS`, `Partituur.pdf` baseline drift `15 -> 25` parts) with `rust_pages == n_pages` and `0` missing NC files.

| Verdict | Hard Gate Criteria | Concrete Action |
|---|---|---|
| **`PROMOTE`** | **ALL** of the following hold:<br>1. **Work-Level Part-Count Lock:** `Partituur.pdf` (9 pages) locks **`15` parts across `9/9` pages** (`0` drift, vs baseline `15 -> 25`) AND held-out multi-page panel `PCLR >= 90%` (strictly `+25 pp` over page-independent baseline) with `100%` stitched `.mscz` compilability.<br>2. **Zero Single-Page Regression:** `NorthStar v0.3 >= 54.8` (`delta >= -0.37` vs `55.17`), **`24/24` NC PASS** (hard gate), and `suite31_hw` `PR` & `HW11_valid` within `-0.005` of baseline.<br>3. **Robustness to Noisy Prefix:** Corrupted-prefix ablation on held-out multi-page works stays within `<= 1.5 pp` of clean-prefix score (proving 20% corruption prevented exposure bias). | Merge `<schema:full>` `<prev_state>` training + sequential inference into `master`, enable `--enable-prev-state-full` as default for `iter27+` flagship SFT and `Arch-V3-2` band/tile carryover, and wire `<prev_state>` chaining into `web/worker.js` for multi-page PDF uploads. |
| **`ITERATE`** | Multi-page part-count drift improves substantially (e.g., `Partituur.pdf` max drift `<= 2` parts or `PCLR >= 70%`) **OR** clean-prefix continuity wins strongly, **BUT** one of the following occurs:<br>- Exposure bias under chained noisy predictions degrades pages `5..9`, OR<br>- Single-page `NS v0.3` dips `> 0.37` pts (indicating `empty_prob = 0.25` was too low for single-page retention), OR<br>- Tacet-staff abbreviation still causes `1–2` part-count slips on dense orchestral pages. | Immediately queue a targeted follow-up experiment (`depends_on: ["2026-12-06T13-36-exp-arch-v3-3-multipage-prev-state"]`) adjusting the diagnosed lever: (a) increase `empty_prob` to `0.35` / `corrupt_prob` to `0.25` (including simulated part-count-drift corruption), (b) add scheduled sampling from page `p-1` model rollouts, or (c) pair with `Arch-V3-2` global thumbnail part-list anchoring. |
| **`DISCARD`** | **ANY** of the following holds:<br>1. `Partituur.pdf` still drifts by `>= 5` parts (`PCLR < 50%`) despite clean `<prev_state>` prefix, showing the decoder ignores the prefix under `<schema:full>`, OR<br>2. Single-page `NorthStar v0.3` drops `> 1.5` pts or fails `24/24` NC (`< 24/24`) with no recoverable cause, OR<br>3. Prefix overhead causes `>= 5%` new `max_len = 4096` truncations on dense conductor pages. | Keep the deterministic `web/score_combiner.js` `logicalMeasures` fix (independent of model training), discard `<prev_state>` SFT prefixing in its current form, and pivot multi-page part-locking to decoder-side constrained grammar / `Arch-V3-2` global thumbnail cross-attention. |
