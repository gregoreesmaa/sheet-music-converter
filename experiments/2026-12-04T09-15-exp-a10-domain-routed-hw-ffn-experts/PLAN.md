# PLAN — EXP-A10: `DomainRoutedFFN` Parallel HW-LoRA SwiGLU Experts (`2026-12-04T09-15-exp-a10-domain-routed-hw-ffn-experts`)

- **Experiment ID:** `EXP-A10` (`2026-12-04T09-15-exp-a10-domain-routed-hw-ffn-experts`)
- **Status:** `PLANNED (READY AFTER iter23_s2)`
- **Baseline Commit:** `e61eeb3`
- **Warm-Start Checkpoint:** `iter23_s2` (`checkpoints/iter23_s2/milestones/step_002000_ema.pt`, or best verified `iter23_s2` milestone)
- **Single Variable Tested:** Attaching zero-initialized parallel bottleneck `SwiGLU_hw(768, r=128)` experts (`+5.90M`) to all `8` global encoder + `12` decoder blocks, gated by a weakly supervised page-level `DomainStyleRouter` (`+0.10M`, total **`+6.00M`** params).

---

## 1. Hypothesis & Architectural Specification

### Problem
In `iter17a_s2`–`iter23_s2`, pushing `83–85%` handwritten (HW) sampling pressure into shared FFN capacity causes a classic printed-vs-handwritten tug-of-war: printed `suite31_hw` clean F1 flickers (`0.9795` on `iter19_s2 2k` → `0.9529` on `iter23_s2 2k` → `0.9434` on `iter23_s2 4k`) whenever the shared SwiGLU weights adapt to cursive ink, omitted clefs, and irregular spacing.

### Mechanism (`tmp-train/mvd/uni_omr_v2.py`)
1. **Page-Level `DomainStyleRouter` (`+0.10M` params):**
   - Inputs: global average + std pooled `p3 (/8, 240ch)` backbone features concatenated with `p2 (/4, 128ch)` summary (`2 × 240 + 2 × 128 = 736`-dim) → `LayerNorm` → `Linear(736, 128)` → `SiLU` → `Linear(128, 1)` → sigmoid scalar `g_hw ∈ [0, 1]` per page.
   - Weakly supervised with `L_domain = λ_dom · BCEWithLogits(logit_hw, is_hw)` (`λ_dom = 0.05`) using existing manifest provenance (`is_hw = 1.0` for `synth_hw` / `real_hw` / `real_hw_pseudo`, `0.0` for printed & non-HW `neg_control`).
   - Stop-gradient option (`--domain-router-detach-backbone`, default `False` with `0.1×` grad scale) prevents `L_domain` from collapsing backbone style invariance.
2. **`DomainRoutedFFN` Parallel HW-LoRA SwiGLU Experts (`+5.90M` params):**
   - Attached to all **`8` global encoder layers** (`n_global_layers=8`) + **`12` `GQADecoderLayer`s** (`n_dec_layers=12`) = `20` blocks (`d_model=768`).
   - Each block adds a parallel bottleneck `SwiGLU_hw(d_model=768, r=128)`:
     - `w1, w2: Linear(768, 128, bias=False)` (`2 × 98,304`), `w3: Linear(128, 768, bias=False)` (`98,304`) → `294,912` params/layer (`0.295M/layer × 20 = 5.90M`).
     - **`w3` is strictly zero-initialized (`nn.init.zeros_(w3.weight)`)**, and per-layer learnable residual scale `s_l` is initialized to `1.0`.
   - Forward equation in every encoder and decoder FFN block:
     ```python
     y = ffn_shared(x) + g_hw * s_l * ffn_hw(x)
     ```
   - **Exact Step-0 Identity Guarantee:** Because `w3 = 0` at step 0, `y == ffn_shared(x)` bit-for-bit across all printed and HW pages on warm-start from `iter23_s2` (zero catastrophic forgetting).
   - **Zero Printed Flicker Property:** Once `DomainStyleRouter` converges (`g_hw < 0.1` on printed, `g_hw > 0.8` on HW), printed pages route almost exclusively through `ffn_shared`, while HW capacity scales independently through `ffn_hw` (and at WebGPU/ONNX export time, `g_hw < 0.05` can even short-circuit `ffn_hw` for zero printed latency overhead).

---

## 2. Anchored Baseline (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

| Benchmark & Metric | `iter23_s2 2k` EMA (Baseline) | `iter23_s2 4k` EMA (Ref) | `EXP-A10` Go-Gate |
| :--- | :---: | :---: | :---: |
| **NorthStar v0.3 (`261p`) `NS` / `NS_nc`** | `52.47` / `51.37` | pending | `>= 54.0` / `>= 54.0` |
| **NorthStar v0.3 `HWM` / `CFR_HWM`** | `40.38` / `25.00%` | pending | `HWM >= 42.5`, `CFR_HWM <= 25.0%` |
| **NorthStar v0.3 `CDR` / `RWP` / `ALS`** | `73.83` / `73.47` / `89.22` | pending | `>= baseline` (zero printed drop) |
| **NorthStar v0.3 `NC` Gate (`24p`)** | `22/24` (`NMHR 8.33%`) | pending | **`24/24` PASS (`NMHR 0.0%`)** |
| **`suite31_hw` (`90p`) `PR clean` / `PR photo`** | `0.9529` / `0.9330` | `0.9434` / `0.9430` | **`PR clean >= 0.978`** (zero flicker!) |
| **`suite31_hw` `HW11_valid clean` / `photo`** | `0.5151` / `0.4510` | `0.5023` / `0.4186` | **`>= +2.0 pp` (`>= 0.5351` / `>= 0.4710`)** |
| **Router Separation (`g_hw`)** | N/A | N/A | **`g_hw < 0.10` printed vs `> 0.80` HW** |

---

## 3. Platform Chosen & Rationale

- **Platform:** **Google Colab `A100` (40 GB, BF16 native)** — strictly `H100 -> A100` retry policy (**ZERO L4 fallback**; `pro200m + 6M` at `1536px` needs A100/H100 bandwidth).
- **Estimated Wall-Clock & Quota Cost:** `2,000` steps (`eff_bs=16`) at `~0.75 steps/s` on A100 ≈ **`~45 min`** (`~8–10 CU` out of active Colab balance).
- **Mandatory 20-Step Pre-Launch Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--steps 20 --log-every 1 --eval-every 999999` before committing to `2k`:
    - `GPU util >= 85%`, `data-wait <= 15%`, `steps/s >= 0.25` (A100), peak VRAM `<= 36 GB`, `0` NaNs, finite `domain_bce_loss`, and exact step-0 logit parity (`max_abs_diff < 1e-5` vs `iter23_s2` when `w3 = 0`).
  - **NO `--torch-compile`** (avoids Inductor recompile stalls on dynamic shapes) and **NO `--channels-last`** (enforced by `iter_recipe.py`).

---

## 4. Identifiers for Follow-Up Queries

- **Colab Session Name:** `exp-a10-slot2` *(update with live runtime/instance ID on launch)*
- **Local Staging / Eval Dir:** `D:\tmp\exp-a10-domain-routed-ffn\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a10-domain-routed-hw-ffn-experts.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_a10_domain_routed_ffn/` (`latest/`, `milestones/step_001000_ema.pt`, `milestones/step_002000_ema.pt`, `milestones/step_002000_raw.pt`)
  - Eval reports:
    - `evals/2026-12-04T09-15-exp-a10-domain-routed-hw-ffn-experts_northstar_v03.json`
    - `evals/2026-12-04T09-15-exp-a10-domain-routed-hw-ffn-experts_suite31_hw.json`

---

## 5. Required Training & Eval Data

- **Training Manifest (`18,408` Exit-0 pure `bekern-full` rows, `0` OOV, `0` eval overlap):**
  - HF Manifest: `datasets/iter23/uni_fullpage_iter23_colab.jsonl`
  - HF Shards: `datasets/iter23/shards/iter23_shard_*.tar`
  - RISM Style Pool: `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`)
  - **License & `VARIANCE.md` Compliance:** 100% commercial-allowlist (OpenScore, PDM-1.0, CC0, MIT/BSD/Apache, `hw-score-sim` `v0.10.19`); **ZERO** `CC-BY-NC`, **ZERO** quarantined BnF Gallica / `cvc-muscima` / `openewld` life+70.
- **Evaluation Benchmarks (STRICTLY v0.3 + `suite31_hw` ONLY):**
  - **NorthStar v0.3 (`261p`, `24` NC):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json`
  - **`suite31_hw` (`90p`: 31 printed + 14 real HW × clean/photo):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json`

---

## 6. Exact Launch Command & Hyperparameters

```bash
python3 -u tmp-train/mvd/uni_omr_v2.py train \
  --recipe iter20 \
  --preset pro200m \
  --bekern-full \
  --require-bekern-full-gt \
  --init-from /content/ckpts/iter23_s2_step_002000_ema.pt \
  --allow-missing-keys \
  --use-domain-routed-ffn \
  --hw-ffn-rank 128 \
  --domain-router-loss-weight 0.05 \
  --stratified-preset v9_iter23 \
  --manifest /content/data/uni_fullpage_iter23_colab.jsonl \
  --rism-style-dir /content/data/rism_style_pool \
  --steps 2000 \
  --eff-bs 16 \
  --lr 3e-5 \
  --new-module-lr-mult 5.0 \
  --warmup-steps 100 \
  --tok-dropout 0.12 \
  --text-aux-loss-weight 0.25 \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --bf16 \
  --no-torch-compile \
  --save-every-minutes 5.0 \
  --milestone-steps 1000,2000 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-prefix checkpoints/exp_a10_domain_routed_ffn \
  --out-dir /content/out/exp_a10
```

> **Short-Proxy EMA Note (`.agents/skills/running-an-experiment/SKILL.md` §4):** Uses `--gpu-ema-decay 0.99 --gpu-ema-every 1` (so at `2,000` steps `0.99^2000 = 1.9e-9`, zero step-0 EMA lag) and evaluates **both** `step_002000_ema.pt` and `step_002000_raw.pt` during scrutiny.

### Post-Run Evaluation Commands (Local RTX 4080 SUPER / Colab)

```powershell
# 1. NorthStar v0.3 (261p) — assert rust_pages == n_pages
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\exp-a10-domain-routed-ffn\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_a10_2k `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn

# 2. suite31_hw (90p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-a10-domain-routed-ffn\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_a10_2k `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn
```

---

## 7. 5-Minute Checkpointing & Remote HF Auto-Resume Plan

- **Local atomic writes:** `--save-every-minutes 5.0` writes `latest/raw.pt.tmp` + `latest/ema.pt.tmp` → `os.replace` so a preempted VM never corrupts a checkpoint.
- **Ephemeral-VM HF sync:** Remote wrapper checks HF `checkpoints/exp_a10_domain_routed_ffn/latest/` on startup; if present, downloads and appends `--resume /content/out/exp_a10/latest/raw.pt` automatically. Rolling sync pushes `latest/` to HF every `10 min` + on `SIGTERM` / clean exit, plus immutable `milestones/step_001000_ema.pt`, `step_002000_ema.pt`, and `step_002000_raw.pt`.
- **Mandatory 3–5 min Health Check-In:** Verify BF16 active, `0` NaNs, `g_hw` mean moving away from `0.5` with clean printed/HW separation, and first 5-min checkpoint written.

---

## 8. Evaluation Gate & Decision Tree

- **Scrutiny Checklist (before verdict):** Compare RAW vs EMA (`step_002000_raw.pt` vs `step_002000_ema.pt`), assert `rust_pages == n_pages` in NorthStar v0.3 report, check `g_hw` histogram on `suite31_hw` (31 printed vs 14 HW) and NorthStar v0.3 (`CDR`/`RWP`/`ALS` vs `HWM`), and verify `0` truncations / `0` silent FP32 fallback.
- **PROMOTE (merge into `iter24` flagship):**
  1. Clean `DomainStyleRouter` separation: mean `g_hw < 0.10` on printed pages AND mean `g_hw > 0.80` on HW pages.
  2. `suite31_hw` **`HW11_valid >= +2.0 pp`** over `iter23_s2` baseline (`>= 0.5351` clean and/or `>= 0.4710` photo).
  3. **Zero printed flicker:** `suite31_hw` **`PR clean >= 0.978`** AND NorthStar v0.3 `CDR/RWP/ALS >= baseline` with `24/24` NC PASS (`NMHR = 0.0%`).
- **ITERATE (spawn follow-up DAG experiment):**
  - If `g_hw` separates cleanly (`< 0.1` vs `> 0.8`) and printed holds `>= 0.978`, but `HW11_valid` gain is `+0.8..+1.9 pp` → queue **`EXP-A10b`** (increase `r=128 -> 192` or unfreeze `ffn_shared` with `0.2×` LR + `0.5×` printed anchor replay) to push past `+2.0 pp`.
  - If `g_hw` collapses toward `0.5` on `RWP` photo-degraded printed pages → queue **`EXP-A10b`** adding photo-printed hard negatives (`is_hw=0`) to `L_domain` + `p2` stroke-width variance feature.
- **DISCARD (drop cleanly):**
  - `HW11_valid` gain `< +0.5 pp` OR `PR clean < 0.960` OR `NS_nc` regresses by `> 1.0 pt` despite healthy `g_hw` separation → log in `OUTCOME.md`, keep `uni_omr_v2.py` flag default `False`, and prioritize `EXP-A11` / `EXP-A12`.
