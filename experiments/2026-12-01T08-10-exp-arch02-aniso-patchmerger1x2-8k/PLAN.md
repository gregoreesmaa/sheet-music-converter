# PLAN — `2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k` (`EXP-ARCH-02`)

## 1. Platform Chosen & Rationale
- **Primary:** **Modal `A100-80GB`** (or `H100`, BF16 native, FlashAttention-2) — Modal Dec-1 `$30/mo` free tier verified ACTIVE (`ap-WsrNAtppsXxJ1vYrYiVwbV`). `max_mem_tokens=6144` at `1536px` with `/8 × /16` tokens requires 80 GB VRAM (`<= 72 GB` with `--grad-checkpoint`).
- **Fallback:** Colab A100-80GB / H100.
- **Estimated Cost:** `~8–12 GPU-hr` on A100-80GB (`~$20–30` Modal credit; `~5–7 GPU-hr` on H100). Run 20-step perf gate (`optimize-training-perf`) + step-0 warm-start parity check before committing full 8k steps.

## 2. Identifiers for Follow-Up Queries
- **Modal Profile:** `gregoreesmaa1` | App: `omr-exp-arch02-patchmerger1x2` (record `app_id` on launch) | Volume: `omr-cache`
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k.json`
  - Checkpoints: `checkpoints/2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k/`
  - Eval JSON: `evals/2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k.json`

## 3. Required Training & Eval Data
- **Manifest:** `D:\tmp\uni_fullpage_iter16c_ready.jsonl` (`60,719` rows; permissive only, `0` OOV, `0` eval overlap, includes `1,004` `v0.9.2` faint-sepia pages) — synced via HF shards (`datasets/iter16c_ready_*.tar`).
- **Warm-Start Checkpoint:** `D:\tmp\iter16b-milestones\step_004000_ema.pt` (HF `checkpoints/iter16b_s2/step_004000_ema.pt`, or best `iter16b_s3` 4k EMA if higher).
- **Eval:** 45-piece `suite31_hw` (`90` pages) + OMR-NorthStar v0.2 (`117` pages, `rust_pages == n_pages` asserted).

## 4. Exact Code Changes & Launch Command
- **Code prerequisites (`tmp-train/mvd/uni_omr_v2.py`, `train_uni_v2.py`):**
  1. Add `PatchMerger1x2(d_model)` (`patch_merge_hw=(1, 2)` in `UniOMRv2Config`, default `(2, 2)` for backward compatibility).
  2. Implement `warm_start_patch_merger_2x2_to_1x2`: initialize `fc1.weight` `(D, 2*D)` from `[W_tl + W_bl, W_tr + W_br]` of `PatchMerger2x2.fc1.weight` `(D, 4*D)`; copy `norm`, `fc2`, and all other 200M weights verbatim (`AspectNormalizedRoPE2D` / `FourierCoordMLP` use normalized `[0,1]` coords).
  3. Add `--axial-zero-init` for 1 `/8` `AxialEncoderLayer` (zero-init `row_attn.out_proj`, `col_attn.out_proj`, `ffn.w2` → exact step-0 identity).
  4. Unit-test step-0 parity + forward/backward shapes on CPU before launch.
- **Pre-Launch Perf Gate (MANDATORY):** 20-step gate (`GPU util >= 85%`, `data-wait <= 15%`, `VRAM <= 72 GB`, step-0 val loss delta `< +0.25` vs `iter16b_s2`).
- **Launch Command (inside Modal container):**
  ```bash
  python -u tmp-train/mvd/train_uni_v2.py \
    --preset iter15_pro200m --patch-merge-hw 1,2 --n-axial-layers 1 --axial-zero-init \
    --init-from /vol/ckpts/iter16b_s2/step_004000_ema.pt \
    --fullpage-manifest /vol/datasets/uni_fullpage_iter16c_ready.jsonl \
    --fullpage-max-dim 1536 --multi-scale --stratified-fullpage \
    --max-mem-tokens 6144 --adaptive-ink-target \
    --struct-token-loss-weight 3.0 --kd-hw-scale 0.0 \
    --lr 2e-4 --muon-lr 2.5e-4 --eff-bs 16 --max-steps 8000 \
    --bf16 --grad-checkpoint --save-every-minutes 5.0 \
    --out-dir /vol/ckpts/exp-arch02-patchmerger1x2
  ```

## 5. 5-Minute Checkpointing & Remote HF Resume Plan
- Atomic `.tmp` → `os.replace` saves every `5.0 min` to Modal Volume `/vol/ckpts/exp-arch02-patchmerger1x2/` (`vol.commit()`), plus HF sync every `15 min` and on exit/SIGTERM to `checkpoints/2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k/`.
- Auto-resume on container restart by checking HF/Volume for `uni_omr_v2_latest.pt` (restoring `model`, `gpu_ema`, and `opt.state_dict()`).

## 6. Evaluation Gate & Decision Tree
- **4k Milestone Check:**
  - **PROMOTE** if HW Clean `>= 0.34`, Debussy Clean `>= 0.42` (`+9 pp`), SQ Clean `>= 0.22`, Printed `>= 0.945`, NC `4/4 PASS (0.0% NMHR)`.
  - **ITERATE** if HW Clean `0.30–0.34` or Debussy gains `< +6 pp` (diagnose router drop rate & `/8` axial gradient norm).
  - **DISCARD / KILL** at 4k if HW Clean `< 0.30` or Debussy Clean `< 0.36` or step-0 parity fails (`Δval_loss >= +0.25`).
- **8k Target:** HW F1 `0.40–0.48`, NorthStar v0.2 `NS 44–50`, `HWM 40–48`.
