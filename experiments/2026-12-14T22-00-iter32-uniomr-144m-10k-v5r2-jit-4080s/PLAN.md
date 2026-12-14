# Experiment Plan: `iter32` — `UniOMR-144M` 10k WSD + Anti-Overfitting Suite + `v5_r2_jit` + Online Rust `doc-photo-degrade` (Local RTX 4080 SUPER)

- **Experiment ID:** `2026-12-14T22-00-iter32-uniomr-144m-10k-v5r2-jit-4080s`
- **Hardware & Budget:** Local RTX 4080 SUPER (`16 GB` WDDM, **`$0 / 0.00` Colab CU** — Dec 2026 budget preserved at `301.79 CU`)
- **Base Commit:** `28f489d` (plus this `PLAN.md` commit before launch)
- **Warm-Start Checkpoint:** `D:\tmp\v3_140m_step0.pt` (fresh surgical projection from `iter29_s2 4k`, `550/550` tensors `strict=True` — avoids `iter31`'s `23.0°` overfit drift and poisoned `lm_head` norm)
- **KD Teacher Checkpoint:** `D:\tmp\iter29_s2_4k\uni_omr_ema_step4000.pt` (Gear-1 `198M`, `NS = 62.46`)
- **Training Manifest:** `D:\tmp\uni_fullpage_v3_140m_v5_r2_jit.jsonl` (`69,193` rows | `30,072` unique `work_id`s | `0` missing | `0` eval/Vault-60 leaks | `0` license violations | `0` RGBA bugs | `0` `<harm>` leaks | `0` `width > 2480`)
  - Includes `+4,952` newly mined digital pages, `+2,696` brand-new unique-work Verovio non-MuseScore engraved clean masters, `+4,000` brand-new unique-work `hw-score-sim` (`clean_for_degrade`) clean ink masters (`hw_sim` unique works `3,363 -> 8,955` **+2.66×**), `+108` net new rescued GOLD, and `+276` new `20c–21c` Rust-verified `real_hw_pseudo` (`1,816` real HW rows at `39.54%` `20c–21c`).
  - `11,142` offline `*_photo.jpg` rows reverted to verified clean masters on disk; **`39,444` JIT-eligible** (`26,435` full `variance_v5` + `13,009` `camera-only` real-sheet phone-photo JIT).

## Hypothesis
`iter31` (`NS=54.73`, `CDR=80.12` ATH, `HWM=42.19`) underperformed `iter29_s2` (`NS=62.46`, `HWM=51.60`) due to 15 proven overfitting root causes (dead-token `747/748` `logit_z_loss` poisoning, `auto_photo_balance` freezing offline photos, `kd_rel_adv_margin=0.0` rejecting `91.6%` of KD tokens, `gpu_ema_cooldown_decay=0.990` discarding plateau weights, `p2_proj` in Muon, `--reg-cooldown-decay` zeroing dropout, `2,898` trapped LilyPond/OSMD rows, `hw_sim` 94% work collapse, and `20–30×` real-HW repetition).

Fixing ALL 15 root causes (`2819bf4` + `28f489d`) + switching to **per-draw JIT Rust `doc-photo-degrade`** (`--online-rust-degrade --online-rust-degrade-prob 0.40 --online-rust-degrade-real-prob 0.60 --online-rust-degrade-profile-mix variance_v5 --real-sheet-jit-mode camera_only`, hitting `global p_eff = 64.9%` `VARIANCE.md v5` parity) + **+2.66× more unique `hw_sim` works & +2,696 new Verovio works** + **`--online-hpo-every 1000`** + **`10k` WSD cosine** + **mandatory post-SFT RLVR (`400` steps GRPO)** + **ProseLayoutHead refresh** should cleanly surpass `iter31` (`54.73`) and target **`NS > 62.46` (new ATH)** on `OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--router-eval-thr 0.03`).

## Pre-Launch Mandatory Gates (`optimize-training-perf`)
1. **20-Step Perf Gate (RTX 4080S, `B=1, ga=8`, `--no-cudnn`, `--grad-checkpoint`):**
   - `GPU util >= 85%`, `data-wait <= 15%`, `VRAM <= 13.8 GiB`, `0` NaNs/OOMs.
   - Verify `--online-rust-degrade` prefetch throughput (`--prefetch-threads 4..6`, `--online-rust-degrade-profile-mix variance_v5`) keeps `data-wait <= 15%`.
2. **Eval Parity & Hygiene Gate:**
   - `audit_hw_variance.py --p-on 0.40 --pixel-sample-n 500`: `0` RGBA bugs, `0` eval/Vault-60 leaks, `0` license violations, `global p_eff = 64.9%` PASS.
   - `test_online_rust_degrade.py` (`12/12` PASS) + `test_async_jit_renderer.py` (`7/7` PASS) + `test_iter31_fixes.py` (`45/45` PASS).

## Exact Training Recipe (`iter32` Stage 1: 10k SFT + KD + Online HPO)
- **Steps:** `10,000` (`B=1, ga=8`, WSD cosine cooldown `0.85 -> 1.0`, `min_lr_ratio=0.10`)
- **Resolution schedule:** `1024px (0..20%) -> 1536px (20..100%)`
- **Optimizer & Discriminative LRs:** Muon (`lr=3e-4`, `p2_proj` excluded) + AdamW (`lr=1.2e-4`), discriminative multipliers (`enc_stem=0.25, enc_stage=0.35, dec_body=0.60, heads=1.0`), `weight_decay=0.05`, `l2_sp_weight=1e-4` toward `v3_140m_step0.pt`
- **Regularization & Anti-Overfit:** `dropout=0.10`, `tok_dropout=0.06`, `label_smoothing=0.03`, `pos2d_jitter_px=4.0`, `no_reg_cooldown_decay`, active-vocab `logit_z_loss` (`747/748` masked), `gpu_ema_decay=0.9985`, `gpu_ema_cooldown_decay=0.0`
- **KD & Pseudo RKL:** `--kd-prob 0.50 --kd-rel-adv-margin -0.03`, `--pseudo-struct-rkl-weight 0.15 --pseudo-rkl-use-ema`
- **JIT Rust Degradation:** `--online-rust-degrade --online-rust-degrade-prob 0.40 --online-rust-degrade-real-prob 0.60 --online-rust-degrade-profile-mix variance_v5 --real-sheet-jit-mode camera_only --real-sheet-jit-strength 0.40`
- **Online HPO:** `--online-hpo-every 1000`
- **Milestones to Eval on `OMR-NorthStar v0.3` (`--router-eval-thr 0.03`):** `step=5000`, `step=10000` (EMA)

## Mandatory Post-SFT Stages (Chained Immediately After `step=10000`)
1. **`iter32_rlvr`:** `400`-step GRPO (`--rlvr-grpo` on `rlvr_megacorp_unlabeled_10k.tar` with `747/748` masked) → NorthStar v0.3 gate.
2. **`iter32_prose_refresh`:** Detached `222k` `ProseLayoutHead` refresh with `hw-score-sim@92867f4` handwritten `prose_boxes` + photometric aug (`Recall@0.5 >= 0.96`).
3. **`learn-from-northstar` 6-scout forensic loop** → ONNX export & WebUI promotion if `NS > 62.46` (`24/24` NC).
