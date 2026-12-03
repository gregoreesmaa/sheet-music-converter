# PLAN — Iter 21 RLVR→SFT Pure `bekern-full` 6k (`iter21_s2`)

## 1. Platform & Budget (`H100 -> A100` ONLY — NO L4 FALLBACK)

- **Platform:** Google Colab Slot 1 (`iter21-slot1`), strictly `H100 -> A100` (20 retry rounds with 60s backoff on transient 503; zero L4 fallback!).
- **Budget:** `6,000` steps (`eff_bs=16`), estimated `~3.5–4.5 h` on A100 (`~35–45 CU`) or `~1.5–2 h` on H100 out of `1,912 CU` balance.
- **Mandatory 20-Step Perf Gate:** Executed automatically on fresh start (`--steps 20 --log-every 5 --eval-every 999999`) before committing to 6k steps.

## 2. Live Identifiers & HF Paths

- **Colab Session:** `iter21-slot1`
- **HF Warm-Start:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (RLVR→SFT distillation, `--init-from`)
- **HF Dataset (`16,814` pure `bekern-full` rows, `audit_hw_variance.py --strict --require-v3-schema --require-bekern-full` Exit 0):**
  - Manifest: `datasets/iter21/uni_fullpage_iter21_colab.jsonl`
  - Shards: `datasets/iter21/shards/iter21_shard_00.tar` .. `iter21_shard_08.tar` (`5.11 GB`)
  - RISM Style Pool (FDA/AdaIN): `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`)
- **HF Output:** `checkpoints/iter21_s2/` (`latest/` rolling every 5 min + `milestones/step_002000_ema.pt`, `step_004000_ema.pt`, `step_006000_ema.pt`)

## 3. Exact Launch Command

```powershell
powershell -ExecutionPolicy Bypass -File experiments\2026-12-03T20-40-iter21-pure-bekern-full-rlvr-init-6k\launch_iter21_slot1.ps1
```

## 4. Evaluation Gate & Decision Tree

Hand off `step_002000_ema.pt`, `step_004000_ema.pt`, and `step_006000_ema.pt` to **Agent 2** for NorthStar v0.2 (`--max-sys-overrun -1`) + `suite31_hw`:
- **PROMOTE → `EXP-L3`:** `NS >= 57` OR `S_expr_text >= 0.45` OR `HW11_valid >= 0.52` with `4/4 NC PASS` → immediately launch **`EXP-L3`** (Verifier-v2 Dr. GRPO) on Colab Slot 2 (`H100 -> A100`) from winning `iter21_s2` EMA!
- **ITERATE → `iter22`:** Fold `EXP-D9 shard_05` + `Wave 6` (`2,162` `20c_21c` real-HW) + `EXP-D10` into `iter22` on Slot 1.
