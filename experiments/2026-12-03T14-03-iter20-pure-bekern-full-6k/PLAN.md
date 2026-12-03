# PLAN — Iter 20 Pure `bekern-full` 6k SFT (`iter20_s2`)

## 1. Platform & Budget

- **Platform:** Google Colab Slot 1 (`iter20-slot1`, `H100` / `A100` 40 GB BF16 preferred, `L4` fallback).
- **Budget:** `6,000` steps (`eff_bs=16`, `bs=2 × ga=8` on A100 for `--aniso-patch-merger`, `bs=4 × ga=4` on H100), estimated `~3.5–4.5 h` on A100 (`~35–45 CU`) or `~1.5–2 h` on H100.
- **Mandatory 20-Step Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):** Executed automatically at the start of `colab_remote_iter20.py` (`--steps 20 --log-every 1 --eval-every 999999` into `/tmp/perf_gate_iter20`, only on fresh start) before committing to the full 6k run. Gate fails closed on OOM/NaN/non-zero rc or VRAM > 36 GB (A100) / > 72 GB (H100).

## 2. Live Identifiers & HF Paths

- **Colab Session:** `iter20-slot1` (`.\.venv\Scripts\colab.exe sessions`)
- **HF Repo:** `gregoreesmaa/sheet-music-converter-omr`
- **Warm-Start:** `checkpoints/iter19_s2/milestones/step_002000_ema.pt` (never `EXP-SSL-01` — discarded due to Gram orthogonal rotation)
- **Dataset (`13,787` pure `bekern-full` rows, `audit_hw_variance.py --strict --require-v3-schema --require-bekern-full` Exit 0):**
  - Manifest: `datasets/iter20/uni_fullpage_iter20_colab.jsonl`
  - Shards: `datasets/iter20/shards/iter20_shard_00.tar` .. `iter20_shard_06.tar` (`4.50 GB`)
  - RISM Style Pool (FDA/AdaIN): `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (`142.3 MB`, `1,500` real RISM pages, already on HF)
- **HF Output:** `checkpoints/iter20_s2/` (`latest/` rolling every 5 min + `milestones/step_002000_ema.pt`, `step_004000_ema.pt`, `step_006000_ema.pt`)
- **Local Staging Dir:** `D:\tmp\colab-iter20` (zero bytes on `C:`)

## 3. Exact Launch Command

```powershell
powershell -ExecutionPolicy Bypass -File experiments\2026-12-03T14-03-iter20-pure-bekern-full-6k\launch_iter20_slot1.ps1
```

## 4. Key Recipe Flags (`iter_recipe.recipe_iter20()`)

- `--preset iter15_pro200m`, `--bekern-full`, `--bekern-full-stage 2`, `--require-bekern-full-gt`
- `text_mode_gate_pos_weight=32.0` (default in `uni_omr_v2.py` @ `6512a56`)
- `--curriculum fullpage`, `--fullpage-frac 1.0`, `--stratified-preset v7_hw85_full`
- `--aug-curriculum-ramp`, `--max-image-repeats 4`, `--aniso-patch-merger`, `--max-mem-tokens 6144`
- `--use-sys-y-aux`, `--sys-y-loss-weight 0.25`, `--struct-token-loss-weight 3.0`, `--expr-token-loss-weight 2.5`
- `--tok-dropout 0.12`, `--kd-prob 0.0`, `--kd-hw-scale 0.0`, `--bf16`, `--grad-checkpoint`, `--fixed-hw-buckets`
- `--steps 6000`, `--wsd-decay-frac 0.15`, `--save-every-minutes 5.0`, milestones `(2000, 4000, 6000)`

## 5. Evaluation Gate & Decision Tree

Hand off `step_002000_ema.pt`, `step_004000_ema.pt`, and `step_006000_ema.pt` to **Agent 2** for `NorthStar v0.2` (`--max-sys-overrun -1`) + `suite31_hw`:
- **PROMOTE:** `NS >= 56` OR `S_expr_text >= 0.45` OR `HW11_valid >= 0.52` with `4/4 NC PASS` → immediately launch **`EXP-L3`** (Verifier-v2 Dr. GRPO) on Colab Slot 2 from winning `iter20` EMA checkpoint!
- **ITERATE:** Strong `S_expr_text` & `PR` gain but HW needs more real-HW/T4 mass → fold `EXP-D9` (`4,500`) + `Wave 6` (`2,162` `20c_21c` real-HW) + `redecode_738` into **`iter21`** on Colab Slot 1!
- **STOP GATE:** If `2k` EMA collapses `PR < 0.90` or `NMHR > 0%` with regression on `HWM`, diagnose immediately before burning `4k–6k`.
