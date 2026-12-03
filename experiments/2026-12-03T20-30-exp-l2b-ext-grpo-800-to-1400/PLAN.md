# PLAN — EXP-L2b_ext Dr. GRPO + Verifier v2 Continuation (`800 -> 1400`)

## 1. Platform & Budget

- **Platform:** Google Colab Slot 2 (`exp-l2b-ext-slot2`, `A100` / `H100` priority Rounds 1–10, `L4` fallback Rounds 11–20).
- **Budget:** `600` additional GRPO steps (`~42 s/step` on A100 ≈ `7.0 h`, `~67 CU`).
- **Preemption / Yield Rule:** If `iter20_s2` or `iter21` finishes SFT with a strictly stronger base checkpoint (`NS >= 56` or `S_expr_text >= 0.45`), stop after the next `200`-step milestone and pivot Slot 2 to **`EXP-L3`**.

## 2. Live Identifiers & HF Paths

- **Colab Session:** `exp-l2b-ext-slot2`
- **HF Warm-Start:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000800.pt`
- **HF Data Shards (already on HF, zero extra storage):**
  - `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar`
  - `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar`
  - `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`
- **HF Output:** `checkpoints/exp_l2b_ext_grpo_800_1400/step_{000200,000400,000600}.pt` (corresponding to cumulative GRPO steps `1000`, `1200`, `1400`).

## 3. Exact Launch Command

```powershell
powershell -ExecutionPolicy Bypass -File experiments\2026-12-03T20-30-exp-l2b-ext-grpo-800-to-1400\launch_exp_l2b_ext_slot2.ps1
```

## 4. Hyperparameter Delta vs `EXP-L2b`

- `--lr`: `4e-6 -> 2e-6` (gentle refinement LR for steps `800 -> 1400`)
- `--max-steps`: `600` (milestones `200/400/600` = cumulative `1000/1200/1400`)
- `--seed`: `142` (fresh curriculum draw order)
- All other Verifier v2 + Dr. GRPO + 70% HW/`T4` + 30% unlabeled real-HW + `--kl-beta 0.05` flags identical to `EXP-L2b`.

## 5. Evaluation Gate & Decision Tree

Hand off `+200` (`1000`), `+400` (`1200`), `+600` (`1400`) to **Agent 2** for NorthStar v0.2 (`--max-sys-overrun -1`) + `suite31_hw`:
- **PROMOTE:** Any milestone beats `NS 54.86` (and `EXP-L2b 800`) with `4/4 NC PASS` → promote to live WebUI & record as new all-time champion.
- **STOP EARLY:** If `+200` (`1000`) regresses `NS` by `>= 1.0` or breaks `4/4 NC PASS`, stop immediately and pivot Slot 2 to `EXP-L3` or `iter21` A100.
