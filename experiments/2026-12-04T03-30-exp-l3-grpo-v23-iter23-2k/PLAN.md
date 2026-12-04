# PLAN — EXP-L3 Verifier-v23 Dr. GRPO (`iter23_s2 2k` Warm-Start)

## 1. Platform & Budget (`H100 -> A100` ONLY — ZERO L4 FALLBACK)

- **Platform:** Google Colab Slot 2 (`exp-l3-slot2`), strictly `H100 -> A100` (30 retry rounds × 60s backoff; zero L4 fallback!).
- **Budget:** `800` GRPO steps (`milestones: 200, 400, 600, 800`), `~9.3h` on A100 (`~89 CU`) or `~4.5h` on H100.

## 2. Live Identifiers & HF Paths

- **Colab Session:** `exp-l3-slot2`
- **HF Warm-Start:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt`
- **HF Data Shards:** `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar`, `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar`, `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar`
- **HF Output:** `checkpoints/exp_l3_grpo_v23_iter23/step_{000200,000400,000600,000800}.pt`

## 3. Exact Launch Command

```powershell
powershell -ExecutionPolicy Bypass -File experiments\2026-12-04T03-30-exp-l3-grpo-v23-iter23-2k\launch_exp_l3_slot2.ps1
```

## 4. Evaluation Gate

Pull every milestone (`200/400/600/800`) to `D:\tmp\exp-l3-milestones\` and hand off to Agent 2 for NorthStar v0.2 + v0.3 (`24/24` NC) + `suite31_hw`. Auto-promote any milestone that beats `NS 54.86` with `4/4` v0.2 & `24/24` v0.3 NC PASS!
