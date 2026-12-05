# PLAN — `EXP-L6-DAPO`: DAPO-Adaptive RLVR (`2026-12-05T10-20-exp-l6-dapo-adaptive-rlvr`)

- **Experiment ID:** `EXP-L6-DAPO` (`2026-12-05T10-20-exp-l6-dapo-adaptive-rlvr`)
- **Status:** `PLANNED` *(blocked on `~185 LOC` `tmp-train/mvd/train_grpo_rlvr.py` prerequisite implementation + `EXP-L5b` baseline numbers at steps `200`/`400`)*
- **Baseline Commit SHA (at planning):** `24561e2` *(update to exact pushed prerequisite commit SHA before launch)*
- **Base to Beat:** `EXP-L5b` (`2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k` — Verifier-`v23` Dr. GRPO on `iter25_s2 step_006000_ema.pt`, `400` steps, `G=4`, `T=0.85`, `ga=2`, `lr=4e-6`, `kl_beta=0.05`, `--unlabeled-frac 0.30`).
- **Warm-Start Checkpoint:** `checkpoints/iter25_s2/milestones/step_006000_ema.pt` (identical warm-start to `EXP-L5b` for a strict apples-to-apples A/B).
- **Scope Note:** `EXP-L6-DAPO` cleanly absorbs `EXP-L6a`'s Cosine LR + Policy EMA from the post-mortem roadmap — zero duplicate work.

---

## 1. Hypothesis & Exact Bugs / Algorithm Changes

### A. Exact Bugs Fixed in `tmp-train/mvd/train_grpo_rlvr.py` (`~185 LOC` Prerequisite)
1. **Half-wired `--ppo-epochs=2` stub (`GRPOConfig.ppo_epochs` L1340, `clip_active` L1736, CLI L2471):**
   - Previously, `ppo_epochs` was parsed into `GRPOConfig` and checked by `clip_active`, but only **1** optimizer update ran per rollout group (so `new_log_probs == old_log_probs` and PPO clipping was a no-op).
   - **Fix:** Implement the true multi-epoch PPO inner loop over cached rollout `old_log_probs` and `ref_log_probs` so `--ppo-epochs 2` performs **2× policy updates per rollout** for only `~+12%` wall-clock time (autoregressive rollout generation dominates step latency).
2. **Silent `~5×` KL dilution in `compute_grpo_loss` (L1381–L1460):**
   - Previously, `pg_loss` was divided by `loss_denom = n_active * max_len` (`n_active * 1536`) while `kl_loss` was divided by `tok_denom` (actual generated token count). On typical `~300`-token pages, `loss_denom / tok_denom ≈ 5×`, making effective `kl_beta` `~5×` stronger than nominal (`~0.25` instead of `0.05`) and starving policy-gradient signal on short/medium pages.
   - **Fix:** Add `--loss-norm token` so both `pg_loss` and `kl_loss` normalize by `tok_denom` (token-level loss normalization), restoring the true nominal `kl_beta = 0.05` balance across page lengths.

### B. DAPO-Adaptive Recipe Upgrades (Exact Flag Delta vs `EXP-L5b`)
- **2× PPO Epochs + Asymmetric DAPO Clip-Higher:** `--ppo-epochs 2 --clip-low 0.20 --clip-high 0.28`
  - Raising the upper clip bound to `0.28` while holding the lower bound at `0.20` prevents entropy collapse and lets low-probability corrective tokens (rare pitches, beams, handwritten stems) gain probability mass without destabilizing high-probability tokens.
- **Token-Level Loss Normalization:** `--loss-norm token`
  - Fixes the `~5×` KL-to-PG imbalance on typical `~300`-token scores while keeping per-token gradient scale uniform.
- **Stratified Sampling Temperature + 1× Non-NC Zero-Variance Retry:** `--temperature 0.85 --temp-spread 0.30 --zero-var-retries 1 --zero-var-temp-step 0.30`
  - Spreads rollout temperatures across `T_g ∈ [0.70, 1.00]` across the `G=4` group (e.g., `[0.70, 0.80, 0.90, 1.00]`) to elicit diverse trajectory hypotheses simultaneously.
  - When a **non-NC** group hits zero reward variance, performs at most `1` retry at `T + 0.30` before falling back to `--zero-var-skip`. **NC pages bypass retry** to preserve `24/24` negative-control precision.
- **Cosine LR Schedule + Policy EMA (absorbs `EXP-L6a`):** `--warmup-steps 20 --min-lr-ratio 0.10 --ema-decay 0.995`
  - Decays LR smoothly from `4e-6` to `4e-7` after `20`-step warmup and maintains a `0.995` EMA policy shadow copy to eliminate `400→800` late-step drift and reduce checkpoint variance.

### C. Hypothesis
Fixing the `--ppo-epochs=2` stub and `~5×` KL dilution while adding DAPO Clip-Higher (`0.20/0.28`), stratified `T_g ∈ [0.70, 1.00]` + 1× non-NC retry, and Cosine LR + Policy EMA (`0.995`) will cut non-NC `zero_var_frac` by `>= 40%`, double useful policy updates per rollout for `+12%` step cost, eliminate late-step drift, and beat `EXP-L5b` at step `400` by **`NS >= +1.0`** (or `+0.5` with `CFR_HWM <= -5 pp`) and **`HW11_valid >= +0.5 pp`** while maintaining **`24/24 NC PASS`**.

---

## 2. Platform, Compute Budget & Follow-Up Identifiers

- **Platform Chosen:** **Google Colab `H100 -> A100` ONLY** (strictly ZERO L4 fallback — `BF16` native, 80 GB VRAM for `G=4`, `max_len=1536`, `max_mem_tokens=6144`, `ppo_epochs=2`).
- **Estimated Wall-Clock & Compute Budget:**
  - `400` steps total (`save_every=200`, `log_every=5`): **`~53–62 CU`** (`~26–31 CU` to reach the step-`200` abort gate; `~+12%` sec/step vs `EXP-L5b` due to 2nd PPO epoch + occasional 1× non-NC retry).
  - Hard ceiling: abort at step `200` if `sec/step > 1.35×` `EXP-L5b`.
- **Follow-Up Query Identifiers:**
  - **Colab Session:** `exp-l6-dapo-slot1` *(default in `launch_exp_l6_dapo.ps1`; or hot-swap live slot via `-ReuseExistingSession`)*
  - **Local Spec Staging Dir:** `D:\tmp\colab-exp-l6-dapo\`
  - **HF Private Hub Repo:** `gregoreesmaa/sheet-music-converter-omr`
  - **HF Checkpoints Prefix:** `checkpoints/exp_l6_dapo_adaptive_rlvr/` (`step_000200.pt`, `step_000200_ema.pt`, `step_000400.pt`, `step_000400_ema.pt`, plus rolling `latest.pt` / `latest_ema.pt`)
  - **HF Run Ledger:** `runs/exp_l6_dapo_adaptive_rlvr.json`
  - **HF Eval Reports:** `evals/exp_l6_dapo_adaptive_rlvr_northstar_v03.json`, `evals/exp_l6_dapo_adaptive_rlvr_suite31_hw.json`
  - **Live Status / Log Commands:**
    ```powershell
    .\.venv\Scripts\colab.exe list
    .\.venv\Scripts\colab.exe exec -s exp-l6-dapo-slot1 --timeout 60 -c "nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv; tail -n 40 /content/runs/exp_l6_dapo_adaptive_rlvr/train.log"
    ```

---

## 3. Required Training & Eval Data (Permissive Only, Zero `CC-BY-NC`)

Identical verified HF Private Hub shards to `EXP-L5b` (verified by `launch_exp_l6_dapo.ps1` before VM provisioning):
1. `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` (labeled curriculum incl. printed + real-HW gold + NC negative controls; zero eval overlap)
2. `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` + `datasets/iter20/exp_d8_hwsim_v01014_full/manifest_shard_04.jsonl` (synthetic HW shard, permissive)
3. `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` (unlabeled real-HW pages, `--unlabeled-frac 0.30`)
4. **Warm-Start Weights:** `checkpoints/iter25_s2/milestones/step_006000_ema.pt`

---

## 4. Exact Launch Command & Hyperparameters

### Pre-Flight Checklist (Mandatory Before Launch)
1. Implement the `~185 LOC` `EXP-L6-DAPO` changes in `tmp-train/mvd/train_grpo_rlvr.py` (true `ppo_epochs=2` loop, `--clip-low`/`--clip-high`, `--loss-norm token`, `--temp-spread`, `--zero-var-retries`/`--zero-var-temp-step`, `--warmup-steps`/`--min-lr-ratio`, `--ema-decay`) + CPU unit tests verifying:
   - 2nd PPO epoch runs with cached `old_log_probs` and asymmetric `clip_low=0.20 / clip_high=0.28`
   - `--loss-norm token` normalizes both `pg_loss` and `kl_loss` by `tok_denom`
   - Stratified `T_g ∈ [0.70, 1.00]` and 1× retry fires on non-NC zero-var groups only (NC bypassed)
   - Cosine LR + Policy EMA (`0.995`) saves both RAW and EMA checkpoints
2. Commit & push the prerequisite PR to `origin master` and update the commit SHA in this `PLAN.md`.
3. Dry-run the launcher to verify all HF shards + CLI flags without provisioning a VM:
   ```powershell
   powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-20-exp-l6-dapo-adaptive-rlvr\launch_exp_l6_dapo.ps1 -DryRun
   ```

### Exact Launch Command
```powershell
# Fresh H100 -> A100 Colab VM:
powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-20-exp-l6-dapo-adaptive-rlvr\launch_exp_l6_dapo.ps1 -sess exp-l6-dapo-slot1

# Or hot-swap an existing live A100/H100 session (zero 503 wait):
powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-20-exp-l6-dapo-adaptive-rlvr\launch_exp_l6_dapo.ps1 -sess iter25-slot2 -ReuseExistingSession
```

### Exact `train_grpo_rlvr.py` Arguments (see `config.json` for machine-readable schema)
```text
--preset iter15_pro200m --bekern-full --aniso-patch-merger
--max-mem-tokens 6144 --max-len 1536
--verifier-version v23 --enable-v23-struct-rewards
--grad-accum 2 --dr-grpo --zero-var-skip --hw-curriculum
--photo-aug-prob 0.50 --unlabeled-frac 0.30
--group-size 4 --top-p 0.95 --kl-beta 0.05 --lr 4e-6
--ppo-epochs 2 --clip-low 0.20 --clip-high 0.28 --loss-norm token
--temperature 0.85 --temp-spread 0.30
--zero-var-retries 1 --zero-var-temp-step 0.30
--warmup-steps 20 --min-lr-ratio 0.10 --ema-decay 0.995
--max-steps 400 --save-every 200 --save-every-minutes 5.0 --log-every 5
--grad-checkpoint --bf16
```

---

## 5. 5-Minute Checkpointing, HF Auto-Resume & Early Health Check-In

- **5-Minute Atomic Checkpointing:** `--save-every-minutes 5.0` writes atomic `.tmp` → `os.replace` rolling checkpoints (both RAW and Policy EMA) plus milestone snapshots at steps `200` and `400`.
- **Ephemeral-VM HF Sync & Auto-Resume:** `colab_remote_grpo_l2b.py` checks `checkpoints/exp_l6_dapo_adaptive_rlvr/` on HF Private Hub at startup to auto-resume from the latest saved step if preempted, pushes milestones + rolling state to HF every `10–15 min` and on `SIGTERM`/exit, and stops the Colab VM in a PowerShell `finally` block (zero idle CU burn).
- **Resume Command (if preempted):** Re-run the exact same `launch_exp_l6_dapo.ps1` command; it automatically detects and resumes from `checkpoints/exp_l6_dapo_adaptive_rlvr/` on HF.
- **Mandatory 3–5 Min Health Check-In:** Within 3–5 min of launch, verify:
  1. `BF16` active on `H100` or `A100` (no CPU/FP32 fallback, zero OOM).
  2. Both PPO epochs executing (`ppo_epoch=0,1`), finite `pg_loss` and `kl_loss` on matched token scale, `clip_frac` non-zero on epoch 2.
  3. Non-NC `zero_var_frac` trending materially lower than `EXP-L5b` and `sec/step <= 1.35×` `EXP-L5b`.

---

## 6. Evaluation Protocol, Hard Kill-Gate & Decision Tree

### Evaluation Protocol (Local RTX 4080 SUPER)
Evaluate **both RAW and Policy EMA** checkpoints (`step_000200*.pt` at the mid-run gate, `step_000400*.pt` at completion) on:
1. **OMR-NorthStar v0.3 (`261p`)** — verify `rust_pages == n_pages` and `24/24 NC` (zero missing-file false passes).
2. **`suite31_hw` (`90p`: 31 printed + 14 real HW × clean/photo)** — report `PR_clean/photo`, `HW14_clean/photo`, `HW11_valid_clean/photo`.

### Hard Kill-Gate vs `EXP-L5b`
| Checkpoint | Gate Type | Exact Thresholds | Action |
|---|---|---|---|
| **Step 200** | **HARD ABORT** | Abort IMMEDIATELY if ANY of: `NS < EXP-L5b@200 - 1.0`, OR `NC < 24/24`, OR `sec/step > 1.35× EXP-L5b` | Stop VM (`colab stop`), write `OUTCOME.md` (`DISCARD` or `ITERATE`), save `~26–31 CU` |
| **Step 400** | **PROMOTE** | Promote iff ALL hold: (`NS >= EXP-L5b@400 + 1.0` OR [`NS >= EXP-L5b@400 + 0.5` AND `CFR_HWM <= EXP-L5b@400 - 5.0 pp`]) AND `NC == 24/24` AND `HW11_valid >= EXP-L5b@400 + 0.5 pp` AND non-NC `zero_var_frac` cut `>= 40%` vs `EXP-L5b` | **PROMOTE**: adopt DAPO-Adaptive as the new default RLVR trainer/recipe for downstream `EXP-L6-DensePRM` / `EXP-L6-MVSC` / `EXP-L6-ADC` / `ReST^EM`; update WebUI if strictly new overall champion |
| **Step 400** | **ITERATE** | Mixed win (e.g., `zero_var_frac` cut `>= 40%` and `24/24 NC`, but `NS` delta in `[+0.25, +1.0)` or RAW vs EMA diverges sharply) | Run forensic `learn-from-northstar` + `learn-from-suite31` scouts, tune single offending knob (e.g., `kl_beta` recalibration post-`5×` fix or `ema_decay`), queue targeted follow-up |
| **Step 400** | **DISCARD** | Fails Step 200 gate or regresses `NS`/`NC`/`HW11_valid` at Step 400 | Revert default recipe to `EXP-L5b`, retain only the verified bug fixes (`ppo_epochs` + KL norm) behind flags, log in `OUTCOME.md` |
