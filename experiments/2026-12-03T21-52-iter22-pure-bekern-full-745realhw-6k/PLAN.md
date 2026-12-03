# PLAN — Iter 22 RLVR→SFT Pure `bekern-full` 6k (`iter22_s2`)

## 1. Platform & Budget (`H100 -> A100` ONLY — NO L4 FALLBACK)

- **Platform:** Google Colab Slot 2 (`iter22-slot2`), strictly `H100 -> A100` (30 retry rounds × 60s backoff; zero L4 fallback!).
- **Budget:** `6,000` steps (`eff_bs=16`), `~3.5–4.5 h` on A100 (`~35–45 CU`) or `~1.5–2 h` on H100.
- **Mandatory 20-Step Perf Gate:** Runs automatically on fresh start before committing to 6k steps.

## 2. Live Identifiers & HF Paths

- **Colab Session:** `iter22-slot2`
- **HF Warm-Start:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (verified peak `NS 54.23`)
- **HF Dataset (`17,855` pure `bekern-full` rows, Exit-0 strict v3 audit):**
  - Manifest: `datasets/iter22/uni_fullpage_iter22_colab.jsonl`
  - Shards: `datasets/iter22/shards/iter22_shard_00.tar` .. `iter22_shard_08.tar` (`5.43 GB`)
  - RISM Style Pool: `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`)
- **HF Output:** `checkpoints/iter22_s2/` (`latest/` rolling every 5 min + `milestones/step_002000_ema.pt`, `step_004000_ema.pt`, `step_006000_ema.pt`)

## 3. Exact Launch Command

```powershell
powershell -ExecutionPolicy Bypass -File experiments\2026-12-03T21-52-iter22-pure-bekern-full-745realhw-6k\launch_iter22_slot2.ps1
```

## 4. Evaluation Gate & Decision Tree

Hand off `step_002000_ema.pt`, `step_004000_ema.pt`, `step_006000_ema.pt` to **Agent 2** for NorthStar v0.2 + v0.3 NC (`24/24`) + `suite31_hw`:
- **PROMOTE → `EXP-L3`:** Winning `iter22_s2` EMA immediately feeds **`EXP-L3`** (Verifier-v2 Dr. GRPO + 30% unlabeled real-HW) on Colab Slot 1/2 (`H100 -> A100`).
