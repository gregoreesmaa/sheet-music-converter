# PLAN — `EXP-L6-ADC`: 7-Bucket Online Learnable-Frontier Curriculum RLVR (`2026-12-05T10-35-exp-l6-adc-frontier-curriculum`)

- **Experiment ID:** `EXP-L6-ADC` (`2026-12-05T10-35-exp-l6-adc-frontier-curriculum`)
- **Status:** `PLANNED` (queued; requires `--adaptive-curriculum` bandit implementation in `tmp-train/mvd/train_grpo_rlvr.py` + `rlvr_megacorp_unlabeled_10k.tar` on HF before launch)
- **Baseline Commit SHA:** `24561e2` (update to exact pushed commit SHA before launch)
- **Base to Beat (1-Variable A/B Control):** `EXP-L5b` (`2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k` — Verifier-`v23` Dr. GRPO on `iter25_s2 step_006000_ema.pt`, `400` steps, `G=4`, `T=0.85`, `ga=2`, `lr=4e-6`, `kl_beta=0.05`, static `--hw-curriculum` + `--unlabeled-frac 0.30`).
- **Companion Files:**
  - [`config.json`](config.json) — 7-bucket priors/floors/caps, bandit `tau=2.0`, `alpha=0.05`, NC auto-alarm, and hard kill-gates
  - [`launch_exp_l6_adc.ps1`](launch_exp_l6_adc.ps1) — Colab `H100 -> A100` ONLY staging & launch script

---

## 1. Hypothesis (Single Variable Isolated)

**Single variable tested:** Replace the static `--hw-curriculum` + fixed `--unlabeled-frac 0.30` prompt sampler with a **7-bucket online learnable-frontier bandit (`--adaptive-curriculum`)** while holding the model, warm-start (`iter25_s2 step_006000_ema.pt`), Verifier-`v23` Dr. GRPO objective, and optimizer hyperparameters identical to `EXP-L5b`.

**Why we expect it to help:**
- Static curriculum ratios waste rollout compute on already-saturated easy prompts (`R >= 0.85`, producing zero-variance groups) and hopeless prompts (`R <= 0.25`, producing flat-low groups), inflating `zero_var_frac` and starving high-leverage bottlenecks (`20c_21c`, `S_expr_text`, `CDR CFR`, and `HWM`).
- A softmax frontier bandit (`tau = 2.0`, EMA `alpha = 0.05`) scores each of 6 active buckets by its **learnable-frontier utility** $U_k$ — peaking at reward $R \approx 0.55$ within the active learning band `0.25 < R < 0.85` and weighted by active-group yield (`1 - zero_var_frac_k`):
  1. `real_hw_gold` (prior `0.16`, floor `0.08`, cap `0.28`)
  2. `unlabeled_megacorp_10k` (`rlvr_megacorp_unlabeled_10k.tar`, prior `0.28`, floor `0.15`, cap `0.38`)
  3. `modern_20c_21c` (prior `0.14`, floor `0.08`, cap `0.26`)
  4. `expr_text_vocal` (prior `0.12`, floor `0.06`, cap `0.24`)
  5. `hw_sim` (prior `0.12`, floor `0.06`, cap `0.22`)
  6. `printed_hard` (prior `0.10`, floor `0.05`, cap `0.20`)
- **`neg_control` safety guardrail (hard-pinned OUTSIDE the bandit):** Because negative-control pages naturally have `R ≈ 1.0` (high `zero_var_frac`), a frontier bandit would otherwise starve `neg_control` to zero and trigger hallucination regressions. Therefore `neg_control` is hard-pinned at **`0.08`** (leaving `0.92` mass for the 6 bandit buckets) and automatically escalates to **`0.15`** (auto-alarm, leaving `0.85` for the bandit) whenever `nc_fp_ema > 0.02`, releasing back to `0.08` only once `nc_fp_ema <= 0.01`.

**Expected impact at `400` steps (`~48 CU`):**
- Cut non-NC `zero_var_frac` by `>= 5 pp` by step 200.
- Lift `NS v0.3` by `>= +1.0` over `EXP-L5b@400` while maintaining `24/24 NC PASS` (`NMHR = 0.0%`).
- Strictly improve `>= 2/3` target bottlenecks: `20c_21c` (`+1.5`), `S_expr_text` (`+0.015`), `CDR CFR` (`<= 13%`), and `CFR_HWM`.

---

## 2. Platform Chosen, Compute Budget & Identifiers

- **Platform:** **Google Colab `H100 -> A100` ONLY** (BF16 native; **ZERO L4 fallback** — L4 VRAM/throughput is insufficient for `G=4` `max_mem_tokens=6144` `max_len=1536` RLVR).
- **Budget:** `400` steps (`~48 CU` total; ~2.5 h on H100 or ~4.0 h on A100), saving milestones at `step_000200.pt` and `step_000400.pt` plus rolling `latest.pt` every `5 min`.
- **Identifiers for Follow-Up Queries:**
  - **Colab Session:** `exp-l6-adc` (default in `launch_exp_l6_adc.ps1`; update here if hot-swapping an existing A100/H100 session)
  - **Local Staging Dir:** `D:\tmp\colab-exp-l6-adc\`
  - **Hugging Face Repo:** `gregoreesmaa/sheet-music-converter-omr` (Private Dataset Hub)
    - Checkpoints: `checkpoints/exp_l6_adc_frontier_curriculum/` (`latest.pt`, `step_000200.pt`, `step_000400.pt`)
    - Run Ledger: `runs/exp_l6_adc_frontier_curriculum.json`
    - Evals: `evals/exp_l6_adc_frontier_curriculum_northstar_v03.json`, `evals/exp_l6_adc_frontier_curriculum_suite31_hw.json`
  - **Status / Log Commands:**
    ```powershell
    .\.venv\Scripts\colab.exe list
    .\.venv\Scripts\colab.exe exec -s exp-l6-adc -c "nvidia-smi; tail -n 30 /content/runs/exp_l6_adc_frontier_curriculum/train.log 2>/dev/null || ls -la /content/runs/exp_l6_adc_frontier_curriculum"
    ```

---

## 3. Required Training & Eval Data (Permissive License Verified)

- **Warm-Start & Frozen KL Reference (`--init-from`):**
  - `checkpoints/iter25_s2/milestones/step_006000_ema.pt` (HF Private Hub)
- **HF Training Shards (ZERO `CC-BY-NC`, ZERO BnF Gallica, ZERO `mozart-k458`, ZERO eval overlap):**
  1. `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` → labeled pool (`real_hw_gold`, `hw_sim`, `printed_hard`, `expr_text_vocal`, `neg_control`)
  2. `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` + `datasets/iter20/exp_d8_hwsim_v01014_full/manifest_shard_04.jsonl` → `modern_20c_21c` + T4 dense polyphony `bekern-full` (`layer_mask=15`)
  3. `datasets/rlvr/rlvr_megacorp_unlabeled_10k.tar` → `unlabeled_megacorp_10k` (10k unlabeled real-HW / archival pages; replaces legacy 1,500-page unlabeled shard)
- **Eval Protocol (Local RTX 4080 SUPER, ZERO cloud CU):**
  - OMR-NorthStar v0.3 (`261p`, asserting `rust_pages == n_pages` and `24/24 NC` non-empty predictions)
  - `suite31_hw` (`45` pieces × `clean`/`photo` = `90p` via `suite31_hw_manifest.json`)

---

## 4. Exact Launch Command & Hyperparameters

```powershell
# Dry-run verification (verifies HF shards + warm-start + writes spec to D:\tmp\colab-exp-l6-adc, touches no VM):
powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-35-exp-l6-adc-frontier-curriculum\launch_exp_l6_adc.ps1 -DryRun

# Fresh H100 -> A100 launch:
powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-35-exp-l6-adc-frontier-curriculum\launch_exp_l6_adc.ps1 -sess exp-l6-adc

# Hot-swap onto an existing live A100/H100 session (zero 503 wait):
powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-35-exp-l6-adc-frontier-curriculum\launch_exp_l6_adc.ps1 -sess iter25-slot2 -ReuseExistingSession
```

**Core `train_grpo_rlvr.py` flags (delta vs `EXP-L5b` highlighted):**
- Architecture: `--preset iter15_pro200m --bekern-full --aniso-patch-merger --max-mem-tokens 6144 --max-len 1536 --grad-checkpoint --bf16`
- Verifier & RLVR: `--verifier-version v23 --enable-v23-struct-rewards --grad-accum 2 --dr-grpo --zero-var-skip --photo-aug-prob 0.50 --group-size 4 --temperature 0.85 --top-p 0.95 --clip-eps 0.2 --kl-beta 0.05 --lr 4e-6`
- **New (`EXP-L6-ADC` single variable):** `--adaptive-curriculum --adaptive-curriculum-config /content/exp_l6_adc_config.json` (7-bucket frontier bandit `0.25 < R < 0.85`, `tau=2.0`, `alpha=0.05`, `neg_control` pinned at `0.08` with `0.15` auto-alarm on `nc_fp_ema > 0.02`, fed by `rlvr_megacorp_unlabeled_10k.tar`)
- Schedule & Checkpointing: `--max-steps 400 --save-every 200 --save-every-minutes 5.0 --log-every 5`

---

## 5. 5-Minute Checkpointing & Ephemeral-VM HF Auto-Resume Plan

- `--save-every-minutes 5.0` writes atomic `.tmp` → `os.replace` rolling `latest.pt` (including bandit EMA/weights state so resume preserves frontier statistics) and milestone `step_000200.pt` / `step_000400.pt`.
- `GrpoHfSyncer` polls every `30 s` and uploads `step_*.pt` + `latest.pt` to `gregoreesmaa/sheet-music-converter-omr/checkpoints/exp_l6_adc_frontier_curriculum/`.
- On startup, the remote runner checks `checkpoints/exp_l6_adc_frontier_curriculum/latest.pt` on HF; if present, it downloads it and passes `--resume-from /content/resume_grpo_l2b_latest.pt --ref-ckpt /content/init_grpo_l2b.pt` automatically.
- **Resume command if preempted:** Re-run `launch_exp_l6_adc.ps1 -sess exp-l6-adc` (auto-resumes from HF `latest.pt`).
- **Mandatory 3–5 min Early Health Check-In:** Confirm `H100`/`A100` BF16 active, `rlvr_megacorp_unlabeled_10k.tar` extracted, all 7 bucket counters non-zero, `neg_control` pinned at `0.08`, finite loss/KL, and first `latest.pt` synced to HF.

---

## 6. Evaluation Gate & Decision Tree (Hard Kill-Gates vs `EXP-L5b`)

| Checkpoint | Gate | Condition | Action |
|---|---|---|---|
| **Step 200** (~24 CU) | **Hard Abort Gate** | `NC < 24/24` **OR** non-NC `zero_var_frac` is NOT `>= 5 pp` lower than `EXP-L5b@200` | **ABORT immediately** (`colab stop -s exp-l6-adc`), save `~24 CU`, write `OUTCOME.md` (`DISCARD` / `ITERATE`) |
| **Step 400** (~48 CU) | **PROMOTE** | `NS v0.3 >= EXP-L5b@400 + 1.0` **AND** `24/24 NC PASS` (`NMHR = 0.0%`) **AND** `>= 2/3` target bottlenecks strictly improved (`CFR_HWM < EXP-L5b@400`, `20c_21c >= +1.5`, `S_expr_text >= +0.015`, `CDR CFR <= 13%`) | **PROMOTE** `--adaptive-curriculum` into default RLVR stack, evaluate WebUI champion promotion, trigger `learn-from-northstar` + `learn-from-suite31` |
| **Step 400** (~48 CU) | **ITERATE** | `24/24 NC PASS` and `zero_var_frac` reduced `>= 5 pp`, but `NS` delta in `[+0.0, +1.0)` or `< 2/3` bottlenecks moved (e.g., bandit over-concentrated on one bucket or `tau`/`caps` need tuning) | Write `OUTCOME.md` (`ITERATE`), run forensic bucket-trajectory audit, and immediately queue tuned follow-up (`depends_on: ["EXP-L6-ADC"]`) |
| **Step 400** (~48 CU) | **DISCARD** | `NS v0.3 < EXP-L5b@400` **OR** `NC < 24/24` **OR** `zero_var_frac` reduction `< 5 pp` with no bottleneck gains | Write `OUTCOME.md` (`DISCARD`), revert to static/orthogonal RLVR winners (`EXP-L6-DAPO` / `EXP-L6-DensePRM` / `EXP-L6-MVSC`) |
