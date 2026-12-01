# PLAN — `2026-12-01T08-10-exp-l1-rlvr-grpo-ordering` (`EXP-L1`)

## 1. Platform Chosen & Rationale
- **Primary:** **Modal `A100-80GB`** (BF16 native; Dec-1 `$30/mo` free tier verified ACTIVE). Supports `B=2, G=4` KV-cached rollouts at `1536px` with frozen KL reference pass in ~4–6 GPU-hr (`~$10–15` Modal credit).
- **Fallback:** Colab A100-80GB (~25–40 CU).
- **Optional Pilot:** 300-step falsification pilot on Local RTX 4080S (`B=1, G=2, --no-cudnn`, ~2.5 GPU-hr, $0) to confirm non-zero group reward variance (`std >= 0.015`) before full A100 run.

## 2. Identifiers for Follow-Up Queries
- **Modal Profile:** `gregoreesmaa1` | App: `omr-exp-l1-rlvr-grpo` (record `app_id` on launch) | Volume: `omr-cache`
- **HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-01T08-10-exp-l1-rlvr-grpo-ordering.json`
  - Checkpoints: `checkpoints/2026-12-01T08-10-exp-l1-rlvr-grpo-ordering/`
  - Eval JSON: `evals/2026-12-01T08-10-exp-l1-rlvr-grpo-ordering.json`

## 3. Required Training & Eval Data
- **Manifest:** `D:\tmp\uni_fullpage_iter16c_ready.jsonl` (`60,719` rows; permissive only, `0` OOV, `0` eval overlap).
- **Warm-Start Policy & Frozen KL Reference:** `D:\tmp\iter16b-milestones\step_004000_ema.pt` (or promoted `iter16b_s3` / `EXP-ARCH-03` 4k EMA) — zero architecture/vocab changes.
- **Eval:** 45-piece `suite31_hw` (`90` pages) + OMR-NorthStar v0.2 (`117` pages, `rust_pages == n_pages` asserted).

## 4. Exact Code Changes & Launch Command
- **Code prerequisites:**
  1. `tmp-train/mvd/rlvr_verifier.py` (+ unit tests): deterministic CPU Python reward `score_bekern_rollout(hyp_ids, ref_ids)` (~1–3 ms/sample):
     `R = 0.45*TokLCS + 0.30*BarNoteF1 + 0.15*I[n_sys==gt_sys]*max(0, 1-|m_pred-m_gt|/m_gt) - 0.10*min(1, RBE/10) - 0.15*I[staff_drop]`
  2. `tmp-train/mvd/train_uni_v2.py`: add `rlvr_grpo_step(...)` reusing `encode_image()` + `precompute_cross_kv()` once per image across all `G=4` rollouts (`T=0.70, top_p=0.92, max_len=min(len(ref)+256, 3584)`), group-normalized advantages, GRPO clipped surrogate (`eps=0.20`), and reverse KL (`beta=0.04`) against frozen `pi_ref`.
  3. Interleave 1 printed SFT anchor step (`--kd-alpha 0.20 --kd-hw-scale 0.0`) per 1 HW GRPO step to prevent printed forgetting.
- **Launch Command:**
  ```bash
  python -u tmp-train/mvd/train_uni_v2.py \
    --preset iter15_pro200m --init-from /vol/ckpts/iter16b_s2/step_004000_ema.pt \
    --fullpage-manifest /vol/datasets/uni_fullpage_iter16c_ready.jsonl \
    --fullpage-max-dim 1536 --stratified-fullpage --kd-hw-scale 0.0 \
    --rlvr-grpo --rlvr-group-size 4 --rlvr-temp 0.70 --rlvr-top-p 0.92 \
    --rlvr-kl-beta 0.04 --rlvr-clip-eps 0.20 --rlvr-every 2 \
    --rlvr-lr 3e-5 --max-steps 1500 --bf16 --grad-checkpoint \
    --save-every-minutes 5.0 --out-dir /vol/ckpts/exp-l1-rlvr-grpo
  ```

## 5. 5-Minute Checkpointing & Remote HF Resume Plan
- Atomic `.tmp` → `os.replace` saves every `5.0 min` to Modal Volume `/vol/ckpts/exp-l1-rlvr-grpo/` (`vol.commit()`) + HF sync every `15 min` and on exit/SIGTERM. Auto-resumes from `uni_omr_v2_latest.pt` (including optimizer + EMA state).

## 6. Evaluation Gate & Decision Tree
- **500-Step Early Gate (KILL):** Kill if mean group reward std `< 0.015`, HW clean `TokLCS` gain `< +0.020`, OR Printed ex-`aloha-oe` drops `> 0.008`.
- **1,500-Step PROMOTE Gate:** Promote if HW clean F1 `>= 0.315` (`+3.85 pp`), HW photo F1 `>= 0.290` (`+3.62 pp`), `HWM >= 31.0`, `HWM CFR <= 55%`, Printed ex-`aloha-oe >= 0.950`, and NC `4/4 PASS (0.0% NMHR)`.
- **Expected Gain:** `ΔHW F1 +0.050 to +0.095`, `ΔNS +6.0 to +11.5` (`34.42 → 40.5–46.0`).
