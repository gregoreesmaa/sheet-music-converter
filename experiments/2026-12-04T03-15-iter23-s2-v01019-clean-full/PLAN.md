# PLAN — Iter 23 Clean True-`bekern-full` 6k SFT (`iter23_s2`)

## 1. Platform & Budget (`H100 -> A100` ONLY — ZERO L4 FALLBACK)

- **Platform:** Google Colab Slot 1 (`iter23-slot1`), strictly `H100 -> A100` (30 retry rounds × 60s backoff on transient 503; **zero L4 fallback**).
- **Budget:** `6,000` steps (`eff_bs=16`), `~4.9h` on A100 (`~47 CU` at `0.315 steps/s`) or `~2.5h` on H100 out of `1,810 CU` balance.
- **Slot 2 Policy:** Keep Slot 2 idle (`0.00 CU/hr`) until `iter23_s2` `step_002000_ema.pt` lands on HF (~1.5h), then immediately launch **`EXP-L3`** (Verifier-v2 Dr. GRPO + staff-count & `<staff-def>` consistency reward) warm-started from `iter23_s2 2k` EMA!

## 2. Mandatory 20-Step Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`)

Executed automatically on fresh start (`--steps 20 --log-every 1 --eval-every 999999`) before committing to 6k steps:
- Pass criteria: `steps/s >= 0.25` (A100) / `>= 0.45` (H100), `0` NaNs, finite nonzero `txt_loss` & `sys_y`/`sys_count` loss, peak VRAM `<= 36 GB` (A100) / `<= 72 GB` (H100), `0` OOMs.
- **NO `--torch-compile`** (`overrides: ["torch-compile=false"]`, avoids >13m step-1 Inductor stall on 31 submodules while retaining 100% of eager Rounds 1–4 speedups).
- **NO `--channels-last`** (enforced by `iter_recipe.py`).

## 3. Live Identifiers & HF Paths

- **Colab Session:** `iter23-slot1`
- **HF Repo:** `gregoreesmaa/sheet-music-converter-omr`
- **Warm-Start:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt`
- **Dataset (`18,408` Exit-0 pure `bekern-full` rows):**
  - Manifest: `datasets/iter23/uni_fullpage_iter23_colab.jsonl`
  - Shards: dynamically discovered `datasets/iter23/shards/iter23_shard_*.tar`
  - RISM Style Pool: `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`)
- **HF Output:** `checkpoints/iter23_s2/` (`latest/` rolling every 5 min + `milestones/step_002000_ema.pt`, `step_004000_ema.pt`, `step_006000_ema.pt`)

## 4. Exact Launch Command & Overrides

```powershell
powershell -ExecutionPolicy Bypass -File experiments\2026-12-04T03-15-iter23-s2-v01019-clean-full\launch_iter23_slot1.ps1
```

Key overrides applied on top of `recipe_iter20()`:
- `stratified-preset=v9_iter23`
- `text-aux-loss-weight=0.25`
- `torch-compile=false`
- `--require-bekern-full-gt` (hardened fail-fast `<part>` + `<staff-def>` + `<staff>` gate)
- `--steps 6000`, milestones `[2000, 4000, 6000]`

## 5. Evaluation Gate & Decision Tree

Hand off `step_002000_ema.pt`, `step_004000_ema.pt`, and `step_006000_ema.pt` to **Agent 2** for NorthStar v0.2 + v0.3 (`24` NC) + `suite31_hw`:
- **IMMEDIATE SLOT 2 HANDOFF:** As soon as `step_002000_ema.pt` lands on HF (~1.5h), pull to `D:\tmp\iter23-milestones\`, notify Parent + Agent 2, and launch **`EXP-L3`** on Slot 2 (`H100 -> A100`).
- **PROMOTE:** Beats `NS 54.86` with `4/4` v0.2 & `24/24` v0.3 NC PASS + `S_expr_text >= 0.40` + `CFR_HWM <= 25%` → promote to live WebUI & feed into `EXP-L3`!
