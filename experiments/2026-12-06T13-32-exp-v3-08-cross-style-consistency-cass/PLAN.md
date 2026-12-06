# PLAN — `2026-12-06T13-32-exp-v3-08-cross-style-consistency-cass` (`EXP-V3-08`)

- **Status:** `PLANNED (QUEUED)`
- **DAG:** `depends_on: []` (Stage 0 CPU `.mss` geometry pre-render can start immediately; Stage 1 GPU training queues for next free Colab A100 slot)
- **Baseline Commit SHA:** `5607901`

---

## 1. Platform Chosen & Rationale

| Stage | Platform | Precision / Hardware | Est. Wall-Clock | Est. Cost / Quota |
|---|---|---|---|---|
| **Stage 0 (CPU Data Prep)** | Local Windows 11 (`Ryzen 7 7800X3D`, 64 GB RAM, `D:\tmp\`) | CPU-only (`CUDA_VISIBLE_DEVICES=""`, `photo-degrade --cpu`) | ~45–90 min (2,000 paired multi-style works × 3 views) | $0 local |
| **Stage 1 (3,000-Step Proxy + Control)** | **Google Colab A100 (40/80 GB)** | Native `BF16`, Flash/CUTLASS SDPA, `--grad-checkpoint` | ~2.5–3.5 hrs per 3k-step arm (~5–7 hrs total for treatment + matched SFT control if control not already cached) | Colab Pro compute units (~18–35 CU) |
| **Stage 2 (OOD Evaluation)** | Local RTX 4080 SUPER (or Colab A100) | `BF16` inference + Rust `assembly-serialize` (`rust_pages == n_pages`) | ~25 min (`NorthStar v0.3` 261p + `suite31_hw` 90p) | $0 local |

**Rationale:** Cross-style KL consistency evaluates two visual views $(x^{(a)}, x^{(b)})$ of the same `bekern` target per paired microbatch, roughly 1.5–1.8× the encoder activation memory of standard SFT; Colab A100 (40/80 GB, native BF16) accommodates this cleanly without WDDM VRAM thrashing and keeps the Local RTX 4080 SUPER free for evals and `iter` runs.

---

## 2. Identifiers for Follow-Up Queries

*(Populate live cloud IDs immediately upon launch and commit/push.)*

- **Colab Session / Runtime:** `PENDING_LAUNCH` (`.\.venv\Scripts\colab.exe` profile; target GPU: `A100`)
- **Colab Launcher Script (to be placed in this folder before launch):**
  - `experiments/2026-12-06T13-32-exp-v3-08-cross-style-consistency-cass/run_colab_exp_v3_08.py`
  - `experiments/2026-12-06T13-32-exp-v3-08-cross-style-consistency-cass/launch_exp_v3_08.ps1`
- **Local Scratch / Milestone Dirs (never on `C:`):**
  - CPU paired-style pre-render: `D:\tmp\exp-v3-08-paired-styles\`
  - Local downloaded checkpoints: `D:\tmp\exp-v3-08-milestones\`
  - Eval outputs:
    - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_08_step3000\`
    - `D:\tmp\uni-omr-suite31-ood\exp_v3_08_step3000\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-32-exp-v3-08-cross-style-consistency-cass.json`
  - Paired style shard: `shards/exp_v3_08_paired_styles_v1.tar`
  - Treatment checkpoints: `checkpoints/exp_v3_08_cross_style_cass/` (`latest.pt`, `latest_ema.pt`, `step_001500_ema.pt`, `step_003000_ema.pt`)
  - Matched SFT control checkpoints: `checkpoints/exp_v3_08_control_sft/` (`latest.pt`, `latest_ema.pt`, `step_003000_ema.pt`)
  - Eval JSONs:
    - `evals/exp_v3_08_cross_style_cass_northstar_v0.3.json`
    - `evals/exp_v3_08_cross_style_cass_suite31_hw.json`
    - `evals/exp_v3_08_control_sft_northstar_v0.3.json`
    - `evals/exp_v3_08_control_sft_suite31_hw.json`

---

## 3. Required Code Changes, Training & Eval Data

### 3.1 Pre-Launch Implementation Checklist (Verified by Unit Tests Before GPU Launch)

1. **Page-Consistent `.mss` Engraving-Geometry Perturbation** (`data-gen/score-render/src/main.rs:614-645` & `tmp-train/mvd/build_full_rerender_v1.py:2555-2637`):
   - Add a deterministic, seeded `EngravingGeometryProfile` (SplitMix64 keyed on `(seed, stem, variant_id)`) that perturbs **~15 MuseScore 4 `<Style>` keys** consistently across all staves/measures of a page while keeping every value inside legible engraving bounds (and preserving `sp@1024 >= 4.5` / `3.0` for `>=12`-staff landscape):
     - `staffLineWidth` (`0.08–0.16` sp; default `0.11`)
     - `stemWidth` (`0.08–0.15` sp; default `0.10`)
     - `barWidth` (`0.13–0.24` sp; default `0.18`)
     - `endBarWidth` (`0.40–0.65` sp; default `0.50`)
     - `doubleBarWidth` (`0.13–0.22` sp; default `0.18`)
     - `doubleBarDistance` (`0.30–0.55` sp; default `0.37`)
     - `beamWidth` (`0.40–0.62` sp; default `0.50`)
     - `beamMaxSlope` (`8–18` deg; default `10`)
     - `slurMidWidth` (`0.16–0.30` sp; default `0.21`)
     - `tieMidWidth` (`0.16–0.30` sp; default `0.21`)
     - `measureSpacing` (`0.95–1.55`; default `1.20`)
     - `bracketWidth` (`0.35–0.60` sp; default `0.45`)
     - `ledgerLineWidth` (`0.11–0.22` sp; default `0.16`)
     - `tupletBracketWidth` (`0.08–0.16` sp; default `0.10`)
     - `hairpinLineWidth` (`0.09–0.17` sp; default `0.12`)
   - Record all 15 sampled keys in per-page provenance JSON (`mss_geom_params`) and verify determinism via `cargo test -p score-render` + Python unit test.
2. **Paired Multi-Renderer View Builder** (`D:\tmp\exp-v3-08-paired-styles\`):
   - Sample `~2,000` commercial-clean, EvalBlocklist-checked scores from the `iter25` base corpus (`openscore_lieder`, `openscore_string_quartets`, `dcml_bach_chorales`, `malerlab_ossq_omr`, `pdmx_dedup_clean` pre-1950 PD allowlist — ZERO `CC-BY-NC`, ZERO `openewld`, ZERO `debussy-omr`, ZERO `cvc-muscima`).
   - For each score/page with identical single-page `[m_start, m_end)` `bekern-full` target, emit paired views:
     - View A: **MuseScore 4 perturbed `.mss`** (randomized 15-key geometry + varied SMuFL/text font)
     - View B: **Verovio 6.4.1** (different SMuFL font & spacing) OR **`hw-score-sim`** handwritten render (matched `bekern` measures)
   - Apply `photo-degrade --cpu` at `65/35` photo/clean parity (satisfying `VARIANCE.md` gates) and pack into `shards/exp_v3_08_paired_styles_v1.tar`.
3. **Cross-Style Logit KL Consistency Loss (`w = 0.10`) + Linear `CASS` Ramp (`0.0 -> 0.20`)** (`tmp-train/mvd/train_uni_v2.py`):
   - Add `--cross-style-kl-weight 0.10` and `--cross-style-pair-prob 0.25` (paired microbatches encode $(x^{(a)}, x^{(b)})$, compute standard CE on both views, plus masked symmetric stop-grad KL $\mathcal{L}_{\text{KL}}$ on non-PAD `tgt_out` logits in FP32 for numerical stability).
   - Extend existing `--cass-prob` (`train_uni_v2.py:2860-2897,6122,7039-7051`, originally from `uni_omr.py:8663-8690`) with `--cass-prob-start 0.0 --cass-prob-end 0.20` linear schedule over `step_frac`.
   - Unit-test on CPU: verify finite gradients, zero NaN under BF16 autocast, masked PAD invariance for KL, and `CASS` ramp schedule monotonicity.

### 3.2 Training & Eval Data Manifests

- **Base SFT Corpus:** `iter25` base (`25,453` rows, strict v4 EXIT 0) + `FontWave-Overnight-7k` (`7,000p`) + repaired `EXP-D14..D16` `synth_hw` + verified `Near-GOLD` / `Wave 12` / `Wave 10` / `Wave 11b` (identical mix between treatment and control).
- **Paired Style Shard (treatment only):** `shards/exp_v3_08_paired_styles_v1.tar` (~2,000 paired multi-renderer works, commercial-clean PD allowlist, EvalBlocklist-verified against all 45 `suite31_hw`, all 261 `NorthStar v0.3`, `gate20`, and `mozart-k458`).
- **Warm-Start Checkpoint (both arms):** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (optionally also verifiable as matched 4k from-scratch if promoted).
- **Eval Suites (STRICT — v0.2 retired):**
  - **OMR-NorthStar v0.3** (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1) — primary focus on **`delta_engraver`** (paired 4 works × 7 engravers including unseen LilyPond, OSMD, Verovio), plus `CDR`, `RWP`, `ALS`, `HWM`, `CFR_HWM`, `M_geom`, `Tier-W`, and `NS`.
  - **`suite31_hw`** (`90p` = 45 pieces × `clean` + `photo` via `data-gen/score-corpus/suite31/suite31_hw_manifest.json`).

---

## 4. Mandatory Pre-Launch 20-Step Perf Gate & Launch Commands

Before committing to the 3,000-step A100 run, activate `.agents/skills/optimize-training-perf/SKILL.md` and run a **20-step perf gate** (`GPU util >= 85%`, `data-wait <= 15%`, zero NaN/Inf, finite KL & CASS losses) and record `steps/s`, `samples/s`, `tokens/s`, and peak VRAM here before launching full 3k steps.

### 4.1 Treatment Arm (`EXP-V3-08`: `.mss` Perturbation + Cross-Style KL `w=0.10` + `CASS 0.0->0.20`)

```bash
python -u tmp-train/mvd/train_uni_v2.py \
  --init-from /content/work/ckpts/iter26b_s2_step_004000_ema.pt \
  --manifest /content/work/data/iter26_train_manifest.jsonl \
  --paired-style-manifest /content/work/data/exp_v3_08_paired_styles.jsonl \
  --cross-style-kl-weight 0.10 \
  --cross-style-pair-prob 0.25 \
  --cass-prob-start 0.0 \
  --cass-prob-end 0.20 \
  --cass-batch-prob 1.0 \
  --max-steps 3000 \
  --lr 3e-5 \
  --warmup-steps 150 \
  --bf16 \
  --grad-checkpoint \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --save-every-minutes 5.0 \
  --save-every 1500 \
  --out-dir /content/work/out/exp_v3_08_cross_style_cass
```

*(Note on short-proxy EMA lag trap per `running-an-experiment/SKILL.md`: use `--gpu-ema-decay 0.99 --gpu-ema-every 1` for 3,000-step proxy runs and compare BOTH RAW and EMA checkpoints during scrutiny.)*

### 4.2 Matched SFT Control Arm (`EXP-V3-08-CTRL`: Identical 3,000 Steps, No `.mss` Perturbation / KL / CASS)

```bash
python -u tmp-train/mvd/train_uni_v2.py \
  --init-from /content/work/ckpts/iter26b_s2_step_004000_ema.pt \
  --manifest /content/work/data/iter26_train_manifest.jsonl \
  --cross-style-kl-weight 0.0 \
  --cass-prob 0.0 \
  --max-steps 3000 \
  --lr 3e-5 \
  --warmup-steps 150 \
  --bf16 \
  --grad-checkpoint \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --save-every-minutes 5.0 \
  --save-every 1500 \
  --out-dir /content/work/out/exp_v3_08_control_sft
```

### 4.3 Evaluation Commands (Run on Both Treatment & Control `step_003000_ema.pt` and `step_003000.pt`)

```powershell
# 1. OMR-NorthStar v0.3 (261p, 24/24 NC; assert rust_pages == n_pages)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --checkpoint D:\tmp\exp-v3-08-milestones\step_003000_ema.pt `
  --pack-dir D:\tmp\northstar-eval-pack-v0.3 `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_08_step3000 `
  --no-strict-validate

# 2. suite31_hw (45 pieces x clean/photo = 90p)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --checkpoint D:\tmp\exp-v3-08-milestones\step_003000_ema.pt `
  --manifest data-gen\score-corpus\suite31\suite31_hw_manifest.json `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_v3_08_step3000
```

---

## 5. 5-Minute Checkpointing & Remote HF Auto-Resume Plan (MANDATORY)

- **Rolling Local Checkpoints:** `--save-every-minutes 5.0` writes atomic `.tmp` → `os.replace` for both raw (`latest.pt`) and EMA (`latest_ema.pt`), plus milestone snapshots at `step_001500` and `step_003000`.
- **Colab Ephemeral-VM HF Sync & Auto-Resume:**
  - On startup, `run_colab_exp_v3_08.py` queries `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/exp_v3_08_cross_style_cass/` (`latest.pt` / `latest_ema.pt` + `trainer_state.json`). If found, it downloads and passes `--resume-from` automatically.
  - A background HF sync loop pushes `latest.pt`, `latest_ema.pt`, and `runs/2026-12-06T13-32-exp-v3-08-cross-style-consistency-cass.json` every **10–15 minutes**, plus a `SIGTERM`/final-exit flush so Colab preemption never loses more than ~10 minutes of GPU work.
  - **Manual Resume Command (if VM preempted):** Re-run `launch_exp_v3_08.ps1` (idempotent HF auto-resume from latest saved step).
- **Mandatory 3–5 Minute Early Health Check:** Inspect live Colab logs & `nvidia-smi` within 3–5 min of launch to verify BF16 active, `GPU util >= 85%`, finite `ce_loss` + `kl_loss`, CASS draft mask firing as scheduled, and first 5-min checkpoint written cleanly.

---

## 6. Evaluation Gate & Hard Decision Tree

### Primary Metrics (vs. Matched 3k SFT Control & `iter26b_s2 4k` Baseline)
- **`NorthStar v0.3` `delta_engraver`** (baseline: `32.02` pts across 4 paired works × 7 engravers incl. unseen LilyPond/OSMD/Verovio)
- **`NorthStar v0.3` Overall `NS`**, `CDR`, `RWP`, `ALS`, `HWM`, `CFR_HWM`, `24/24 NC` gate (must assert `rust_pages == n_pages` and 0 missing prediction files)
- **`suite31_hw` (90p)** `printed_clean`, `printed_photo`, `hw_clean`, `hw_photo`, `all45_clean/photo`
- **RAW vs. EMA sanity check** on both arms

### Decision Tree

| Verdict | Exact Quantitative Condition | Mandatory Action |
|---|---|---|
| **`PROMOTE`** | `delta_engraver` drops **`>= 6.0` pts** (`32.02 -> <= 26.02`) **OR** (`CDR`/`RWP` gains **`>= +2.0`** **AND** `NS >= control + 1.5`) **with zero `HWM` regression** (and `24/24 NC PASS`) | Merge `.mss` 15-key randomization into `score-render` & `build_full_rerender_v1.py`, wire `--cross-style-kl-weight` + linear `CASS` ramp into `iter27+` and `UniOMRv3` flagship recipes. |
| **`ITERATE`** | `CASS` cuts `CFR_HWM` cleanly (e.g., `>= 4` pts reduction) **but** cross-style KL slows convergence or degrades `CDR`/`RWP` (or vice versa) | Immediately queue a 2-arm factorial ablation (`EXP-V3-08b`: `CASS`-only vs. `.mss`+KL-only, `depends_on: ["2026-12-06T13-32-exp-v3-08-cross-style-consistency-cass"]`) to isolate the winning component and tune `w_kl` / `cass_prob_end`. |
| **`DISCARD`** | `delta_engraver` improves **`< 2.0` pts** (`> 30.02`) **AND** `NS < control + 0.5` | Document failure mode in `OUTCOME.md`, keep `.mss` randomization optional/off by default, and do not add KL/CASS overhead to `iter27+`. |

---

## 7. Post-Completion Protocol

Upon completion of Stage 2 evaluation, immediately activate:
1. `.agents/skills/experiment-finished/SKILL.md` (pull artifacts, verify VMs stopped, scrutinize RAW vs EMA & `rust_pages == n_pages`, write `OUTCOME.md`, amend provider skills).
2. `.agents/skills/learn-from-northstar/SKILL.md` and `.agents/skills/learn-from-suite31/SKILL.md` (6-scout forensic analysis on `delta_engraver` per-engraver deltas and `CFR_HWM` recovery cases).
