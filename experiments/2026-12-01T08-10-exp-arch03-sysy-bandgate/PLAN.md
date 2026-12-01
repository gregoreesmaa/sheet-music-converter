# PLAN — `2026-12-01T08-10-exp-arch03-sysy-bandgate` (`EXP-ARCH-03`)

## 1. Platform Chosen & Rationale
- **Primary:** **Modal `A100-40GB`** (`~4–6 GPU-hr`, `~$8–12` Modal credit, BF16 native).
- **Alternative (zero cloud cost):** **Local RTX 4080 SUPER** (`1536px`, `B=1, accum=8, --no-cudnn`, `VRAM <= 13.8 GB`, `~6–10 GPU-hr`) once local GPU is free.
- **Offline Prep:** `~0.2 GPU-hr` `StaffUNet2D` (`v34-hwsim`) batch pass to precompute `/4` staff-band pseudo-masks + per-system `y_center` targets for HW rows.

## 2. Identifiers for Follow-Up Queries
- **Modal Profile:** `gregoreesmaa1` | App: `omr-exp-arch03-sysy-bandgate` (record `app_id` on launch) | Volume: `omr-cache`
- **Local Out Dir (if local):** `D:\tmp\exp-arch03-sysy-bandgate\`
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-01T08-10-exp-arch03-sysy-bandgate.json`
  - Checkpoints: `checkpoints/2026-12-01T08-10-exp-arch03-sysy-bandgate/`
  - Eval JSON: `evals/2026-12-01T08-10-exp-arch03-sysy-bandgate.json`

## 3. Required Training & Eval Data
- **Manifest:** `D:\tmp\uni_fullpage_iter16c_ready.jsonl` (`60,719` rows incl. `1,004` `v0.9.2` faint-sepia; permissive only, `0` OOV, `0` eval overlap) + precomputed `/4` `StaffSegHead` / `SysYHead` targets.
- **Warm-Start Checkpoint:** `D:\tmp\iter16b-milestones\step_004000_ema.pt` (100% warm-start compatible; `SysYHead` & `StaffSegHead` already exist in checkpoint).
- **Eval:** 45-piece `suite31_hw` (`90` pages) + OMR-NorthStar v0.2 (`117` pages, `rust_pages == n_pages` asserted).

## 4. Exact Code Changes & Launch Command
- **Code prerequisites (`tmp-train/mvd/uni_omr_v2.py`, `train_uni_v2.py`, `preprocess_archival.py`):**
  1. Supply `sys_y_target` & `staff_seg_target` in `forward_and_loss_v2` so `_skip_dead_aux_heads` no longer skips `SysYHead` and `StaffSegHead` (`--use-sys-y-aux --sys-y-loss-weight 0.35 --use-staff-seg-aux --staff-seg-loss-weight 0.30`).
  2. Add zero-init `CrossAttnBandGate` (`<0.05M` params, `gamma_h=0.0` → exact step-0 identity) on YOCO cross-attention banks `(0, 3, 7)` adding `-w_h * (y_mem - y_hat_sys)^2`.
  3. Add training-only cross-attention vertical monotonicity loss `L_mono = 0.25 * mean(relu(y_attn(sys_k) - y_attn(sys_{k+1}) + 0.05))`.
  4. Apply `--sepia-contrast-boost` at `p=0.5` on low-contrast sepia/archival training rows + gated ON at eval.
  5. CPU unit tests confirming step-0 forward identity with `iter16b_s2` before launch.
- **Launch Command:**
  ```bash
  python -u tmp-train/mvd/train_uni_v2.py \
    --preset iter15_pro200m --init-from /vol/ckpts/iter16b_s2/step_004000_ema.pt \
    --fullpage-manifest /vol/datasets/uni_fullpage_iter16c_ready.jsonl \
    --fullpage-max-dim 1536 --multi-scale --stratified-fullpage \
    --struct-token-loss-weight 3.0 --kd-hw-scale 0.0 \
    --use-sys-y-aux --sys-y-loss-weight 0.35 \
    --use-staff-seg-aux --staff-seg-loss-weight 0.30 \
    --cross-attn-band-gate --sys-mono-loss-weight 0.25 --sepia-contrast-boost \
    --lr 2e-4 --muon-lr 3e-4 --eff-bs 16 --max-steps 8000 \
    --bf16 --grad-checkpoint --save-every-minutes 5.0 \
    --out-dir /vol/ckpts/exp-arch03-sysy-bandgate
  ```

## 5. 5-Minute Checkpointing & Remote HF Resume Plan
- Atomic `.tmp` → `os.replace` every `5.0 min` + HF sync every `15 min` and on exit/SIGTERM. Auto-resumes `model`, `gpu_ema`, and `opt.state_dict()` from `uni_omr_v2_latest.pt`.

## 6. Evaluation Gate & Decision Tree
- **4k Milestone PROMOTE Gate:** Faint-sepia 3-piece mean `>= 0.22` (up from `0.090`), HW Clean `TokLCS >= 0.45` (`+10 pp` over `0.353`), HW Clean F1 `>= 0.34`, Printed `>= 0.945`, NC `4/4 PASS (0.0% NMHR)`.
- **4k KILL Gate:** Faint-sepia mean `< 0.14` OR `TokLCS < 0.38` OR Printed `< 0.935`.
- **Expected Gain:** `ΔHW F1 +0.10 to +0.18` (`0.277 → 0.38–0.46`), `ΔNS +8 to +14` (`34.4 → 42–48`), fixing 3→2 / 4→3 staff collapse on `berceuse` and `lindaraja`.
