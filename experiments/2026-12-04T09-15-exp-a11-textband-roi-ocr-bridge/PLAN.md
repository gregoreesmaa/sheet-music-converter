# PLAN — EXP-A11: `TextBandROIBridge` Stride-4/8 Text-Band OCR Head (`2026-12-04T09-15-exp-a11-textband-roi-ocr-bridge`)

- **Experiment ID:** `EXP-A11` (`2026-12-04T09-15-exp-a11-textband-roi-ocr-bridge`)
- **Status:** `PLANNED (READY AFTER iter23_s2)`
- **Baseline Commit:** `e61eeb3`
- **Warm-Start Checkpoint:** `iter23_s2` (`checkpoints/iter23_s2/milestones/step_002000_ema.pt`, or best verified `iter23_s2` milestone)
- **Single Variable Tested:** High-resolution `/4–/8` text-band visual token bridge (`TextBandScorer` + top-`K_text=256` projection + `AspectNormalizedRoPE2D` + gated `TextCrossAttn` in top-4 `GQADecoderLayer`s `8..11`, total **`+2.80M`** params) directly targeting `Learn23-05` (`S_expr_text_nonempty = 0.0196`).

---

## 1. Hypothesis & Architectural Specification

### Problem (`Learn23-05`)
Forensic analysis of `iter23_s2 2k` on NorthStar v0.3 (`261p`) revealed that while macro `S_expr_text = 0.2745` (inflated by empty-text pages), **`S_expr_text_nonempty = 0.0196`** — i.e., actual lyrics (`<sys_lyr>`), tempo headings (`<tempo>`), directions (`<dir>`), and chord symbols (`<harm>`) are almost completely illegible to the decoder. Root cause: `PatchMerger1x2` + `InkTokenRouterV2` compress memory horizontally to stride `/16`, blurring `8–12 px` lyric/tempo glyphs into `< 1` horizontal token and dropping inter-system text bands with lower ink density than staff systems.

### Mechanism (`tmp-train/mvd/uni_omr_v2.py`)
1. **`TextBandScorer` on `p2 (/4, 128ch)` + `p3 (/8, 240ch)` (`+0.15M` params):**
   - Downsample `p2` via `PixelUnshuffle(2)` or stride-2 depthwise-separable conv aligned to `/8` (preserving `/4` vertical+horizontal glyph strokes) and fuse with `p3 (/8, 240ch)` → lightweight 2-layer `Conv2d` saliency head (`240 + 128 -> 128 -> 1`) predicting per-patch text-band probability `s_text(y, x)`.
   - Weakly/explicitly supervised with `L_text_roi` (pseudo/GT text-band mask from `bekern-full` `<sys_lyr>`/`<tempo>`/`<dir>`/`<harm>` inter-system regions when available, plus end-to-end gradient from `TextCrossAttn` via straight-through top-`K` gating).
2. **Top-`K_text = 256` High-Res Text Visual Token Bridge (`+0.55M` params):**
   - Select top `K_text = 256` spatial patches from the fused `/4–/8` feature map (`368ch` → `Linear(368, 768)` + `RMSNorm`, `~0.55M`), attaching normalized 2D coordinates `(y/H, x/W)` encoded via the existing **`AspectNormalizedRoPE2D`** module.
   - Keeps memory overhead tiny (`+256` KV tokens vs `6,144` music memory tokens = `+4.2%` KV footprint, and only computed for top-4 decoder layers).
3. **Gated `TextCrossAttn` in Top-4 `GQADecoderLayer`s (`8..11`, `+2.10M` params):**
   - Insert a dedicated GQA cross-attention sub-block (`TextCrossAttn`, `n_heads=12`, `n_kv_heads=2`, `head_dim=64`, `~0.525M/layer × 4 = 2.10M`) into `dec_layers[8..11]` attending to the `K_text=256` high-res text tokens.
   - **Zero-initialized output projection (`nn.init.zeros_(text_cross_attn.out_proj.weight)`)** guarantees exact step-0 identity parity with `iter23_s2` on warm-start.
   - **Gated by existing `text_mode_gate`:**
     ```python
     g_txt = torch.sigmoid(self.text_mode_gate(h)).detach_or_ste()  # shape [B, T, 1]
     h = h + g_txt * self.text_cross_attn(self.text_ca_norm(h), text_mem, text_coords)
     ```
   - Because `text_mode_gate` is trained to fire (`> 0.75`) only on Layer-3 text spans (`<sys_lyr>`, `<tempo>`, `<dir>`, `<harm>`, `<reh>`, `<fb>`) and stays `< 0.05` on Layer-1/2 music tokens, music decoding suffers **zero interference** while text tokens gain full `/4–/8` OCR resolution.

---

## 2. Anchored Baseline (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

| Benchmark & Metric | `iter23_s2 2k` EMA (Baseline) | `EXP-A11` Go-Gate |
| :--- | :---: | :---: |
| **NorthStar v0.3 (`261p`) `s_expr_text_nonempty`** | **`0.0196`** (`Learn23-05`) | **`>= 0.3500` (`+33 pp`!)** |
| **NorthStar v0.3 `S_expr_text` / `S_expr`** | `0.2745` / `0.5537` | `S_expr_text >= 0.50`, `S_expr >= 0.65` |
| **NorthStar v0.3 `NS` / `NS_nc`** | `52.47` / `51.37` | **`NS_nc >= 54.0`** |
| **NorthStar v0.3 `S_note` / `S_struct` / `HWM`** | `0.8257` / `0.8855` / `40.38` | **`0` music regression (`>= baseline - 0.002`)** |
| **NorthStar v0.3 `NC` Gate (`24p`)** | `22/24` (`NMHR 8.33%`) | **`24/24` PASS (`NMHR 0.0%`)** |
| **`suite31_hw` (`90p`) `PR clean` / `HW11_valid clean`** | `0.9529` / `0.5151` | **`0` music regression (`>= baseline - 0.003`)** |

---

## 3. Platform Chosen & Rationale

- **Platform:** **Google Colab `A100` (40 GB, BF16 native)** — strictly `H100 -> A100` retry policy (**ZERO L4 fallback**).
- **Estimated Wall-Clock & Quota Cost:** `2,000` steps (`eff_bs=16`) at `~0.75 steps/s` on A100 ≈ **`~45 min`** (`~8–10 CU`).
- **Two-Stage Freeze Schedule (within the 2k proxy):**
  - **Steps `0..500`:** Freeze music FFN & music cross-attention (`--freeze-music-ffn-steps 500`) so `TextBandScorer`, `/4–/8` projection, `TextCrossAttn`, and `text_mode_gate` align cleanly without perturbing music weights.
  - **Steps `500..2000`:** Unfreeze full model at low base LR (`2e-5`) while keeping `3×` LR on `TextBandROIBridge` modules.
- **Mandatory 20-Step Pre-Launch Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--steps 20 --log-every 1 --eval-every 999999` before committing to `2k`:
    - `GPU util >= 85%`, `data-wait <= 15%`, `steps/s >= 0.25` (A100), peak VRAM `<= 36 GB`, `0` NaNs, finite `txt_loss` + `text_gate_loss`, and exact step-0 music logit parity (`max_abs_diff < 1e-5` when `text_cross_attn.out_proj = 0`).
  - **NO `--torch-compile`**, **NO `--channels-last`**.

---

## 4. Identifiers for Follow-Up Queries

- **Colab Session Name:** `exp-a11-slot2` *(update with live runtime/instance ID on launch)*
- **Local Staging / Eval Dir:** `D:\tmp\exp-a11-textband-roi-bridge\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a11-textband-roi-ocr-bridge.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_a11_textband_roi_bridge/` (`latest/`, `milestones/step_000500_ema.pt`, `milestones/step_002000_ema.pt`, `milestones/step_002000_raw.pt`)
  - Eval reports:
    - `evals/2026-12-04T09-15-exp-a11-textband-roi-ocr-bridge_northstar_v03.json`
    - `evals/2026-12-04T09-15-exp-a11-textband-roi-ocr-bridge_suite31_hw.json`

---

## 5. Required Training & Eval Data

- **Training Manifest (`18,408` Exit-0 pure `bekern-full` rows with rich Layer-3 text spans: `<sys_lyr>`, `<tempo>`, `<dir>`, `<harm>`, `<reh>`, `<fb>`):**
  - HF Manifest: `datasets/iter23/uni_fullpage_iter23_colab.jsonl`
  - HF Shards: `datasets/iter23/shards/iter23_shard_*.tar`
  - RISM Style Pool: `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`
  - **License & `VARIANCE.md` Compliance:** 100% commercial-allowlist; **ZERO** `CC-BY-NC`, **ZERO** eval overlap.
- **Evaluation Benchmarks (STRICTLY v0.3 + `suite31_hw` ONLY):**
  - **NorthStar v0.3 (`261p`, `24` NC):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json`
  - **`suite31_hw` (`90p`):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json`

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
  --use-textband-roi-bridge \
  --textband-k-tokens 256 \
  --textband-dec-layers 8,9,10,11 \
  --freeze-music-ffn-steps 500 \
  --stratified-preset v9_iter23 \
  --manifest /content/data/uni_fullpage_iter23_colab.jsonl \
  --rism-style-dir /content/data/rism_style_pool \
  --steps 2000 \
  --eff-bs 16 \
  --lr 2e-5 \
  --new-module-lr-mult 5.0 \
  --warmup-steps 100 \
  --tok-dropout 0.12 \
  --text-aux-loss-weight 0.35 \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --bf16 \
  --no-torch-compile \
  --save-every-minutes 5.0 \
  --milestone-steps 500,2000 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-prefix checkpoints/exp_a11_textband_roi_bridge \
  --out-dir /content/out/exp_a11
```

> **Short-Proxy EMA Note (`.agents/skills/running-an-experiment/SKILL.md` §4):** Uses `--gpu-ema-decay 0.99 --gpu-ema-every 1` and compares **both** `step_002000_ema.pt` and `step_002000_raw.pt` on NorthStar v0.3 + `suite31_hw`.

### Post-Run Evaluation Commands

```powershell
# 1. NorthStar v0.3 (261p) — assert rust_pages == n_pages & inspect s_expr_text_nonempty
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\exp-a11-textband-roi-bridge\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_a11_2k `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn

# 2. suite31_hw (90p)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-a11-textband-roi-bridge\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_a11_2k `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn
```

---

## 7. 5-Minute Checkpointing & Remote HF Auto-Resume Plan

- **Local atomic writes:** `--save-every-minutes 5.0` writes `latest/raw.pt.tmp` + `latest/ema.pt.tmp` → `os.replace`.
- **Ephemeral-VM HF sync:** Remote wrapper checks HF `checkpoints/exp_a11_textband_roi_bridge/latest/` on startup and auto-resumes with `--resume` if found; syncs rolling checkpoints to HF every `10 min` + on `SIGTERM` / final exit, plus `milestones/step_000500_ema.pt`, `step_002000_ema.pt`, and `step_002000_raw.pt`.
- **Mandatory 3–5 min Health Check-In:** Verify `TextBandScorer` selects non-degenerate spatial patches (entropy > 0, not stuck on margins), `txt_loss` drops faster than `iter23_s2` baseline, music CE stays flat during steps `0..500`, and VRAM `<= 36 GB`.

---

## 8. Evaluation Gate & Decision Tree

- **Scrutiny Checklist:** Compare RAW vs EMA, assert `rust_pages == n_pages` on NorthStar v0.3, check per-tag recall (`<sys_lyr>`, `<tempo>`, `<dir>`, `<harm>`), verify `text_mode_gate` firing precision on NC pages (must NOT hallucinate text on `24` NC pages!), and check `0` truncations.
- **PROMOTE (merge into `iter24` flagship + ONNX export):**
  1. **NorthStar v0.3 `s_expr_text_nonempty >= 0.35`** (up from `0.0196`, `>= +33 pp`).
  2. **`0` music regression:** `suite31_hw` `PR clean` & `HW11_valid` within `-0.003` of `iter23_s2` baseline AND NorthStar v0.3 `S_note >= 0.824`, `HWM >= 40.3`.
  3. **`24/24` NC PASS (`NMHR = 0.0%`)** (zero text hallucination on blank/negative-control pages).
- **ITERATE (spawn follow-up DAG experiment):**
  - If `s_expr_text_nonempty` lands in `0.15–0.34` with `0` music regression → queue **`EXP-A11b`** (increase `K_text = 256 -> 512`, add explicit `TextBandScorer` bbox supervision from `hw-score-sim` & `score-render` text rects, or expand `TextCrossAttn` to `dec_layers[6..11]`).
  - If `s_expr_text_nonempty >= 0.35` but NC pages leak text tokens → queue **`EXP-A11b`** tightening `mode_gate_conf_thresh` (`0.75 -> 0.85`) and adding `2.5%` text-heavy hard-NC pages (`nc03-hard-chord-lyric`).
- **DISCARD (drop cleanly):**
  - `s_expr_text_nonempty < 0.15` OR music F1 (`S_note` / `HW11_valid`) drops `> 1.5 pp` despite the 500-step music FFN freeze → log in `OUTCOME.md`, keep flag default `False`, and diagnose whether `text_mode_gate` vs `bekern-full` tokenizer is the true bottleneck.
