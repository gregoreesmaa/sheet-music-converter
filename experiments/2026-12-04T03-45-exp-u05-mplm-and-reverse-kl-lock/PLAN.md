# PLAN — EXP-U05: Cross-Paradigm Measure-Level Partial Loss Masking (M-PLM) + Reverse-KL Syntax Lock (`2026-12-04T03-45-exp-u05-mplm-and-reverse-kl-lock`)

- **Experiment ID:** `EXP-U05` (`2026-12-04T03-45-exp-u05-mplm-and-reverse-kl-lock`)
- **Tier:** Tier 2 — Bulletproofed Unlabeled Pseudo-Labeling & Distillation
- **Status:** `PLANNED (QUEUED)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** `iter23_s2` SFT checkpoint (`step_002000_ema.pt` or `4k` EMA) + `EXP-L2b` / `EXP-L3` RLVR checkpoint

## 1. Hypothesis & Mechanism

Naive full-page pseudo-labeling poisons the decoder on noisy measures and causes structural/NC drift (`CFR_HWM` jumps when weak pseudo-labels corrupt `<sys>`, `<bar>`, `<staff>`, and EOS). **EXP-U05** makes unlabeled pseudo-labeling safe via three orthogonal safeguards:
1. **Cross-Paradigm Measure-Level Partial Loss Masking (`M-PLM`):** Decode each unlabeled archival HW page with **two distinct paradigms** (`EXP-L2b`/`EXP-L3` RLVR + `iter23_s2` SFT) across **5-view TTA** (`multi-scale × contrast`). Keep the full teacher-forced context `tgt_in` intact, but set **`tgt_out = pad_id`** (zero CE gradient) on any measure where the two paradigms disagree, mean token entropy exceeds threshold, or `mscz-rs` bar-math fails. Only consensus, bar-math-valid measures supervise the student!
2. **Frozen-Reference Reverse-KL Syntax Lock:** Apply `compute_generalized_jsd_loss(beta=0.0)` (mode-seeking reverse-KL) against the frozen `iter23_s2` reference model specifically on structural tokens (`<sys>`, `<bar>`, `<staff>`, `clef-*`, `key*`, `time-*`, `<eos>`) so pseudo-labeled updates cannot drift syntax or inflate `CFR_HWM` / `NMHR`.
3. **Visual-Scribe & Complexity-Balanced Curriculum (`VSC-Curr`):** Balance accepted pseudo-labeled pages across frozen-encoder scribe clusters (`K=16`) and staff-count / polyphony complexity buckets (preventing easy 1-staff monophonic pages from dominating the pseudo-label pool).

**Expected Impact:** Unlocks thousands of partially-clean real archival HW pages safely, projecting **`+8–14 pp` HW F1** while capping **`CFR_HWM` drift `<= +1.0%`**.

## 2. Platform Chosen & Rationale

- **Platform:** **Colab A100 (BF16)** for 5-view cross-paradigm mining + `4k`-step M-PLM training (or **Local RTX 4080 SUPER** for mining + `2k`-step proxy).
- **Estimated Wall-Clock & Cost:** `~3 h` A100 (`~29 CU`) for mining `5,000` pages + `~3.5 h` A100 (`~34 CU`) for `4k`-step M-PLM training.

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-u05-mplm-a100` (assigned on launch)
- **Local Staging Dir:** `D:\tmp\exp-u05-mplm\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u05-mplm-and-reverse-kl-lock.json`
  - Mined M-PLM shard: `datasets/exp_u05/exp_u05_mplm_masked_pseudo.tar`
  - Checkpoints: `checkpoints/exp_u05_mplm/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u05-mplm-and-reverse-kl-lock_eval.json`

## 4. Required Training & Eval Data

- **Unlabeled HW Pool:** `5,000+` commercial-allowlist archival HW pages (`18c–21c`, zero `CC-BY-NC`, zero BnF Gallica, zero eval overlap).
- **Labeled Anchor Mix:** `iter23` labeled full-page manifest (`85%` labeled + `15%` M-PLM pseudo-labeled batches, preserving `neg_control >= 2.0%`).
- **Teacher Checkpoints:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (SFT) + `checkpoints/exp_l2b/` or `checkpoints/exp_l3_grpo_v23_iter23/` (RLVR).

## 5. Exact Launch Command & Hyperparameters

```powershell
# Step 1: Mine cross-paradigm M-PLM masked targets (5-view TTA + bar-math + VSC-Curr)
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u05_mine_mplm.py `
  --sft-ckpt D:\tmp\iter23_s2\step_002000_ema.pt `
  --rlvr-ckpt D:\tmp\exp-l3-milestones\step_000400.pt `
  --unlabeled-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --tta-views 5 --max-measure-entropy 0.35 --min-accepted-measure-frac 0.30 `
  --vsc-clusters 16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\exp-u05-mplm\mined

# Step 2: Train UniOMR with M-PLM partial masks + Reverse-KL syntax lock (beta=0.0)
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --mplm-manifest D:\tmp\exp-u05-mplm\mined\mplm_manifest.jsonl `
  --mplm-batch-frac 0.15 `
  --revkl-ref-ckpt D:\tmp\iter23_s2\step_002000_ema.pt `
  --revkl-struct-weight 0.25 --revkl-beta 0.0 `
  --steps 4000 --bf16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u05-mplm
```

## 6. 5-Minute Checkpointing & Resume Plan

- Both mining and training save atomically (`*.tmp` → `os.replace`) every `5.0 min` (`--save-every-minutes 5.0`); on ephemeral Colab VMs, push mined page shards & rolling checkpoints to HF `checkpoints/exp_u05_mplm/` every `10–15 min` and auto-resume from HF on startup.
- **Resume command:** Re-run with `--resume` (or HF auto-resume launcher).

## 7. Evaluation Gate & Decision Tree

- **Pre-Train Mining Gate:** Accepted measures must have `>= 92%` precision on a 25-page eyeball spot-check, and VSC-Curr must span `>= 12/16` scribe clusters with `>= 40%` multi-staff (`>= 2` staves) pages.
- **Metrics:** `suite31_hw` (`HW11_valid`, `PR`), NorthStar v0.2 (`NS`, `HWM`, `CFR_HWM`, `4/4` NC) & v0.3 (`24/24` NC).
- **PROMOTE:** `HW11_valid` improves `>= +3.0 pp` OR `HWM >= +3.5 Q`, with `CFR_HWM` drift `<= +1.0%`, `PR` drift `<= -0.5 pp`, and `100%` NC PASS → scale M-PLM to `20k` pages for `iter24`.
- **ITERATE:** `HW11_valid` gains `+1.0..+2.9 pp` OR `CFR_HWM` drifts `+1.1..+3.0%` → raise `revkl-struct-weight` (`0.25 -> 0.50`) or tighten measure agreement threshold (`entropy <= 0.25`).
- **DISCARD:** `HW11_valid` gain `< +1.0 pp` OR `CFR_HWM` drifts `> +3.0%` / NC fails → discard M-PLM and pivot to `EXP-U06` / `EXP-U08`.
