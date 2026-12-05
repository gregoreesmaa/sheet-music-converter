# PLAN — `EXP-L6-DensePRM`: Bar/System-Level Dense Process-Reward RLVR (`2026-12-05T10-25-exp-l6-dense-prm-rlvr`)

- **Experiment ID:** `EXP-L6-DensePRM` (`2026-12-05T10-25-exp-l6-dense-prm-rlvr`)
- **Status:** `PLANNED (STAGED — READY TO LAUNCH ONCE DensePRM CODE LANDS ON origin/master)`
- **Baseline to Beat:** `EXP-L5b` (`2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k` — Verifier-`v23` Dr. GRPO on `iter25_s2 step_006000_ema.pt`, `G=4`, `T=0.85`, `ga=2`, `lr=4e-6`, `kl_beta=0.05`, `--unlabeled-frac 0.30`)
- **Baseline Repo SHA (pre-DensePRM):** `24561e2` *(launch script records exact `git rev-parse HEAD` at launch time; commit & push DensePRM implementation before launching)*
- **Warm-Start Checkpoint (`--init-from`):** `checkpoints/iter25_s2/milestones/step_006000_ema.pt` (identical to `EXP-L5b`)
- **Config & Launcher:**
  - [config.json](config.json)
  - [launch_exp_l6_dense_prm.ps1](launch_exp_l6_dense_prm.ps1)

---

## Hypothesis & Single-Variable Mechanism

- **Single Variable Isolated vs `EXP-L5b`:** Enable token-span-level dense process-reward credit assignment (`--dense-prm --dense-prm-alpha 0.35`) while holding model initialization, dataset shards, verifier version (`v23` + `--enable-v23-struct-rewards`), group size (`G=4`), temperature (`0.85`), `kl_beta` (`0.05`), `lr` (`4e-6`), and optimizer schedule identical to `EXP-L5b`.
- **Mechanism (`~295 LOC` across `rlvr_grpo.py`, `rlvr_clean_verifier.py`, `train_grpo_rlvr.py`):**
  1. **Zero Extra Forward Passes (`0` extra GPU fwd/bwd):** All dense rewards are computed analytically on CPU during verification (`<0.1 ms` per rollout) by backtracking the 2-bit Needleman-Wunsch (NW) DP table in `compute_dp_note_f1_per_bar` alongside `_walk_parse_and_meter_per_bar`.
  2. **Exact `[t_start, t_end)` Token-Span Mapping:** Maps structured musical process rewards directly onto their exact token spans in `seq_ids[b, g, 1:]`:
     - **Header span (`r_hdr`):** Key/clef/time-signature header accuracy.
     - **Per-bar spans (`r_bar(k)`):** Per-bar `DP_Note_F1` (via NW DP backpointer), per-bar metric completeness (`r_meter`), and per-bar staff/voice structure (`r_staff`).
     - **Per-system & terminal spans (`sys_match(s)` + `<eos>` completeness):** Per-system alignment match and premature-`<eos>` truncation penalty.
  3. **Advantage Blending (`α = 0.35`):** Combines global sequence-level Dr. GRPO advantage with per-token span advantage:
     ```text
     A(t) = (1 - α) * A_global + α * A_local(t),   α = 0.35
     ```
  4. **Negative-Control (NC) Bypass (`α = 0.0`):** On all `neg_control` prompts, `α` is forced to `0.0` so negative-control pages receive pure sequence-level reward with zero partial-span credit leakage, preserving `24/24 NC PASS` (`NMHR = 0.0%`).
- **Expected Effect:** Standard sequence-level GRPO smears a single scalar advantage across all `<=1536` tokens of a multi-system page, penalizing clean bars when a later bar truncates or rewarding corrupted bars when the rest of the page is strong. Localizing per-bar `DP_Note_F1`, `r_meter`, `r_staff`, and per-system/`<eos>` completeness onto `[t_start, t_end)` token spans should sharpen policy gradients on multi-system handwritten manuscripts — lifting `NS v0.3 >= +0.75` and `HW11_valid >= +0.50 pp` while reducing `CFR_HWM` at zero extra forward-pass cost.

---

## 1. Platform Chosen & Rationale

- **Platform:** Google Colab **`H100 -> A100` ONLY** (`ZERO L4 fallback`; BF16 native) via `.\.venv\Scripts\colab.exe`.
- **Compute Budget & Wall-Clock:** **`~44–52 CU`** for **`400` steps** (`~3.5–4.5 h` on A100 40/80 GB or `~2.5–3.2 h` on H100; `step_000200.pt` at ~2 h for the step-200 hard kill-gate, `step_000400.pt` at ~4 h). Because DensePRM requires **`0` extra forward passes** (`<0.1 ms` CPU DP backtrack), wall-clock and CU burn match `EXP-L5b` at 400 steps.
- **Hot-Swap Option:** Pass `-ReuseExistingSession -sess <live_session>` to restart the kernel on an already-provisioned Colab `A100`/`H100` VM with zero 503 provisioning wait; otherwise the launcher provisions a fresh `H100 -> A100` VM.

---

## 2. Identifiers for Follow-Up Queries

- **Colab Session Name (default):** `exp-l6-dense-prm` *(override via `-sess` if hot-swapping an existing VM)*
- **Local Staging Directory:** `D:\tmp\colab-exp-l6-dense-prm\`
- **Remote Runner Script:** `experiments\2026-12-03T11-10-exp-l2b-grpo-v2-drgrpo-unlabeled\colab_remote_grpo_l2b.py`
- **Hugging Face Private Dataset Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Checkpoints: `checkpoints/exp_l6_dense_prm_rlvr/` (`step_000200.pt`, `step_000400.pt`)
  - Run ledger: `runs/2026-12-05T10-25-exp-l6-dense-prm-rlvr.json`
  - Eval JSONs:
    - `evals/exp_l6_dense_prm_rlvr_step200_northstar_v03.json`
    - `evals/exp_l6_dense_prm_rlvr_step400_northstar_v03.json`
    - `evals/exp_l6_dense_prm_rlvr_step400_suite31_hw.json`
- **Quick Operational Commands:**
  ```powershell
  # Dry-run stage & HF shard verification (does not touch Colab)
  powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-25-exp-l6-dense-prm-rlvr\launch_exp_l6_dense_prm.ps1 -DryRun

  # Fresh H100 -> A100 launch
  powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-25-exp-l6-dense-prm-rlvr\launch_exp_l6_dense_prm.ps1

  # Hot-swap on an existing live A100/H100 Colab session
  powershell -ExecutionPolicy Bypass -File experiments\2026-12-05T10-25-exp-l6-dense-prm-rlvr\launch_exp_l6_dense_prm.ps1 -sess <live-sess> -ReuseExistingSession

  # Check live session / stop manually if needed
  .\.venv\Scripts\colab.exe list
  .\.venv\Scripts\colab.exe stop -s exp-l6-dense-prm
  ```

---

## 3. Required Training & Eval Data

- **Warm-Start Checkpoint:** `checkpoints/iter25_s2/milestones/step_006000_ema.pt` (verified on HF before launch).
- **Training Shards on HF (`gregoreesmaa/sheet-music-converter-omr`) — Commercial-Clean, ZERO `CC-BY-NC`, identical to `EXP-L5b`:**
  1. `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` → `exp_l2b_labeled`
  2. `datasets/iter20/exp_d8_hwsim_v01014_full/exp_d8_hwsim_v01014_full_shard_04.tar` → `exp_d8_shard04` (paired with `datasets/iter20/exp_d8_hwsim_v01014_full/manifest_shard_04.jsonl`)
  3. `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` → `exp_l2b_unlabeled`
- **Eval Protocol (RTX 4080 SUPER, apples-to-apples vs `EXP-L5b`):**
  - **OMR-NorthStar v0.3 (`261p`):** Assert `rust_pages == n_pages` and `24/24 NC PASS` (`NMHR == 0.0%`).
  - **`suite31_hw` (`90p`, 45 pieces × clean/photo via `suite31_hw_manifest.json`):** Report `PR_clean/photo`, `HW14_clean/photo`, `HW11_valid_clean/photo`.

---

## 4. Exact Launch Command & Hyperparameters

All hyperparameters are frozen in [config.json](config.json). The launcher passes the following `train_args` to `tmp-train/mvd/train_grpo_rlvr.py` via `/content/run_spec_grpo_l2b.json`:

```text
--preset iter15_pro200m
--bekern-full
--aniso-patch-merger
--max-mem-tokens 6144
--max-len 1536
--verifier-version v23
--enable-v23-struct-rewards
--dense-prm
--dense-prm-alpha 0.35
--grad-accum 2
--dr-grpo
--zero-var-skip
--hw-curriculum
--photo-aug-prob 0.50
--unlabeled-frac 0.30
--group-size 4
--temperature 0.85
--top-p 0.95
--clip-eps 0.2
--kl-beta 0.05
--lr 4e-6
--max-steps 400
--save-every 200
--log-every 5
--grad-checkpoint
--bf16
```

---

## 5. Checkpointing, HF Sync & Early Health Check-In

- **Checkpointing & Ephemeral-VM Auto-Resume:**
  - Milestones saved at `step_000200.pt` and `step_000400.pt` (`--save-every 200`) and uploaded immediately to `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/exp_l6_dense_prm_rlvr/` by `colab_remote_grpo_l2b.py`.
  - On restart/preemption, re-running `launch_exp_l6_dense_prm.ps1` automatically detects the latest checkpoint in `checkpoints/exp_l6_dense_prm_rlvr/` on HF and resumes cleanly.
  - `finally { colab.exe stop -s $sess }` guarantees zero idle GPU burn on completion or error.
- **Mandatory 3–5 Minute Post-Launch Health Check:**
  - Verify `BF16` active on `H100`/`A100`, finite `loss`/`kl`/`reward`, non-empty dense-PRM bar/system span coverage, `α = 0.0` bypass active on `neg_control` rows, and `sec/step` within `<= 1.05×` of `EXP-L5b` (confirming `0` extra forward passes).

---

## 6. Hard Kill-Gate & Decision Tree (vs `EXP-L5b`)

### Step-200 Hard Abort / Kill-Gate (Evaluate `step_000200.pt` Immediately)
**ABORT** the run (stop VM before burning steps 201–400) if **ANY** of the following triggers:
1. `NS v0.3 < EXP-L5b@200 - 0.50`
2. `NC < 24/24` (any negative-control regression)
3. `CFR_HWM > EXP-L5b@200 + 5.0 pp`

### Step-400 Final Verdict Gate (`step_000400.pt` vs `EXP-L5b@400`)
- **`PROMOTE`** (adopt DensePRM into the flagship RLVR recipe & combined `EXP-L6` stack) **IFF ALL** hold:
  - `NS v0.3 >= EXP-L5b@400 + 0.75`
  - `HWM >= EXP-L5b@400`
  - `CFR_HWM <= EXP-L5b@400`
  - `HW11_valid >= EXP-L5b@400 + 0.50 pp`
  - `24/24 NC PASS` (`NMHR == 0.0%`)
- **`ITERATE`** (immediately formulate and queue a follow-up experiment in the DAG per `experiment-finished/SKILL.md`):
  - Passes `24/24 NC PASS` and improves `HWM`/`HW11_valid` (`>= +0.50 pp`) or cuts `CFR_HWM`, but misses `NS >= +0.75` (e.g., `α = 0.35` over-/under-weights local span credit → queue targeted `α ∈ {0.20, 0.50}` or span-variance normalization follow-up).
- **`DISCARD`**:
  - Trips the step-200 kill-gate, regresses `NC < 24/24`, or fails to improve `NS` / `HWM` / `HW11_valid` at step 400.
