# PLAN — `2026-12-16T00-45-iter34-uniomr-144m-32k-v64-4080s`

## 1. Platform & Pre-Launch 25-Step Perf Gate (PASSED)
- **Hardware:** Local RTX 4080 SUPER (`16 GB` WDDM, BF16, NCHW, `--no-cudnn`, `B=1, ga=8`, `$0 / 0 CU`).
- **25-Step Perf Gate (`task-2124`, 2026-12-16):**
  - `status = PASS`
  - `mean_step_s = 2.665s` (`0.375 steps/s`, `3.00 samples/s`, ~`23.7h` for `32k` steps; `~3.0h` per `4k` milestone)
  - `data_wait = 0.3%` (`<= 15%`)
  - `peak_vram = 5.53 GiB` (`<= 13.8 GB`)
  - `nonfinite_skips = 0`
  - Live 4-engine JIT verified (`verovio`, `lilypond`, `musescore`, `hw_sim`), visually eyeballed across 3 QA rounds (all 4 Verovio defects + ghosted opacity + ossia offset fixed & verified `56/56` pytest PASS).

## 2. Data, Checkpoints & Active HPO / Differentiable Parameters
- **Manifest:** `D:\tmp\uni_fullpage_v3_140m_v6_r1_jit.jsonl` (`68,608` rows, `0` static hygiene blockers, `0` eval leakage vs `657` eval slugs / `426` eval paths).
- **Symbolic JIT Catalog:** `D:\tmp\symbolic_score_catalog_iter33.jsonl` (`88,847+` commercial-clean works).
- **Warm-start (`--init-from`):** `D:\tmp\uniomr-144m-iter32\uni_omr_v2_ema_best.pt` (`step=10000`, clean pre-RLVR `v3_rebalanced_140m`).
- **Closed-Loop Deficit JSON (`G10`):** `D:\tmp\iter33_northstar_deficits.json` (`LilyPond 36.6% / MuseScore 32.6% / Verovio 30.8%`).
- **Active HPO:**
  - In-training online HPO: `--online-hpo-every 1000 --online-hpo-eta 0.35 --online-hpo-arms buckets,kd_alpha,aug_prob,tok_dropout,lr_mult`
  - Outer-loop `G10` JIT re-weighting: `DeficitJitController` (`D:\tmp\iter33_northstar_deficits.json`)
  - Post-checkpoint decode/router HPO: evaluated at every `4k` milestone with updated Bucket B (`mscz-rs@c14b09c`) + Bucket C (`eval_uni_northstar_infer.py`) guards.

## 3. Exact Launch Command
```powershell
$env:TMP="D:\tmp"; $env:TEMP="D:\tmp"
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_uni_v2.py `
  --preset v3_rebalanced_140m --bekern-full --bekern-full-stage 2 --require-bekern-full-gt `
  --adaptive-ink-target --max-mem-tokens 4096 --curriculum fullpage --fullpage-frac 1 `
  --max-systems-per-page 16 --stratified-fullpage --stratified-preset v13_iter29 `
  --max-image-repeats 4 --val-count 16 --val-real-hw-count 16 --fullpage-max-dim 1280 `
  --multi-scale --fixed-hw-buckets --max-seq-len 4096 --optimizer muon `
  --muon-lr 0.0002 --lr 0.0001 --weight-decay 0.01 --no-decay-1d --grad-clip 1 `
  --lr-schedule wsd --warmup-steps 1000 --wsd-decay-frac 0.2 --min-lr-ratio 0.05 `
  --steps 32000 --pos2d-lr-scale 0.25 --schema-mask-v1 --use-sys-y-aux `
  --sys-y-loss-weight 0.25 --use-sys-count-aux --sys-count-loss-weight 0.25 `
  --no-use-staff-seg-aux --staff-seg-loss-weight 0 --struct-token-loss-weight 3 `
  --state-token-loss-weight 2.5 --expr-token-loss-weight 1.5 --logit-z-loss-weight 0.0001 `
  --label-smoothing 0 --mtp-loss-weight 0.05 --text-aux-loss-weight 0.1 `
  --saliency-loss-weight 0.1 --stroke-hog-weight 0 --bd3-repair-weight 0 `
  --mixstyle-prob 0 --tok-dropout 0.12 --cass-prob 0 --augment --aug-prob 0.75 `
  --aug-curriculum-ramp --gpu-ema-decay 0.9985 --gpu-ema-every 5 `
  --save-every-minutes 5 --save-ema-milestones 0 --keep-ema-milestones 10 `
  --ema-milestone-steps 4000,8000,12000,16000,20000,24000,28000,32000 `
  --best-min-step 2000 --eval-every 2000 --eval-ema-only --eval-max-len 1024 `
  --log-every 10 --seed 42 --bf16 --grad-checkpoint --teacher-drop-step 6000 `
  --auto-post-sft-rlvr --post-sft-rlvr-steps 400 --post-sft-rlvr-lr 1e-05 `
  --online-rust-degrade --online-rust-degrade-prob 0.55 --online-rust-degrade-profile-mix variance_v5 `
  --dedup-offline-photos --online-jit-render --online-jit-render-workers 4 `
  --online-jit-render-prob 0.20 --online-jit-render-catalog D:\tmp\symbolic_score_catalog_iter33.jsonl `
  --online-jit-v64-perturb --online-jit-sym-perturb-prob 0.18 --online-jit-cutmix-prob 0.12 `
  --online-jit-deficit-json D:\tmp\iter33_northstar_deficits.json `
  --enable-g6-visual-aug --enable-g9-loader-parity `
  --g11-batch-fda-prob 0.10 --g11-local-band-mixstyle-prob 0.25 --g11-style-norm-drop-prob 0.10 `
  --g11-online-polarity-prob 0.015 --g11-enc-patch-drop-prob 0.05 --g11-style-adv-weight 0.02 `
  --g11-dual-view-prob 0.08 --g11-visual-group-dro `
  --online-hpo-every 1000 --online-hpo-eta 0.35 --stream-telemetry-interval 500 `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v6_r1_jit.jsonl `
  --batch-size 1 --grad-accum 8 --num-workers 0 --prefetch-threads 4 --no-cudnn `
  --out-dir D:\tmp\uniomr-144m-iter34 `
  --init-from D:\tmp\uniomr-144m-iter32\uni_omr_v2_ema_best.pt
```

## 4. 4k Milestone Eval & Learning Decision Tree
- Every `4,000` steps (`uni_omr_v2_ema_step004000.pt` .. `step032000.pt`), run `OMR-NorthStar v0.3` (`261p`, `24/24` NC) + 6-scout `learn-from-northstar` loop:
  - **Continue `iter34`:** `NS` / `HWM` / `M_geom` climbing cleanly, `24/24` NC PASS, no blocking model/data defect.
  - **Stop early → `iter35`:** If 6-scout learning uncovers a high-leverage model/data fix that makes continuing `iter34` suboptimal.
  - **Promote (`NS > 62.46`, `24/24` NC):** Run `iter34_prose_refresh`, `--raw-decode` `Δ_heur`, `eval_vault60_blind.py`, and Safari-safe WebGPU + NPU ONNX export.
