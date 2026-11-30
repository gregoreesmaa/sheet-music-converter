# PLAN — Iter 16a Ordering & Clean HW Remix 24k (`iter16a_s2` + `iter16a_kdhw`)

## 1. Hypothesis & Motivation

`learn64` forensics (`D:\tmp\learn64\`) on Iter 15 64k (`step_064000_ema.pt`) established:
1. **HW bag-to-sequence ordering collapse accounts for ~85% of HW loss:** `TokF1 0.758 -> LCS 0.290 -> NoteF1 0.209` (`0` OOV at 265 vocab).
2. **Real-HW data starvation & poisoning:** Iter 15 recycled a small archival pool `~353x` and included `1,130` poisoned/double-degraded real-HW rows.
3. **Diminishing returns past 16k–24k:** Iter 15 gained only `~+0.02` HW between `16k` and `64k`.

Therefore, `iter16a` keeps the proven 265-vocab `iter15_pro200m` architecture (deferring `bekern-full` to Iter 17), warm-starts from `D:\tmp\iter15-milestones\step_064000_ema.pt`, trains for `24,000` steps on the purged & `bekern_canon`-canonicalized `uni_fullpage_iter16.jsonl` (`55,261` rows) with `v5_iter16_24k` remix weights, and adds targeted structural ordering supervision (`--struct-token-loss-weight 2.0`, `--cass-start-frac 0.20`).

## 2. Training Configuration (`recipe_iter16a` / `s2_full`)

- **Init:** `--init-from D:\tmp\iter15-milestones\step_064000_ema.pt` (staged on HF for Colab)
- **Data:**
  - Full-page (`85%`): `D:\tmp\uni_fullpage_iter16.jsonl` (`55,261` rows, `1,130` poisoned real-HW rows purged, `0` OOV, `0` eval overlap), `--stratified-fullpage --stratified-preset v5_iter16_24k`
  - Strips (`15%`): `D:\tmp\real-hw-strips-iter7\` (`6,213` bar-clean strips, `--hw-frac 0.30`, `--strip-batch-size 4`)
- **Resolution & Sequence:** `--fullpage-max-dim 1536 --multi-scale --fixed-hw-buckets --max-seq-len 3840 --max-systems-per-page 16 --adaptive-ink-target`
- **Optimizer & Schedule:** `muon+adamw`, `lr=2.5e-4`, `steps=24000`, `warmup=500`, `min_lr_frac=0.20`, `--bf16 --grad-checkpoint`, GPU EMA `decay=0.9985` every `5` steps.
- **Ordering & Aug:** `--struct-token-loss-weight 2.0`, `--cass-batch-prob 0.5 --cass-prob 0.30 --cass-start-frac 0.20`, `--augment --aug-prob 0.75 --rism-fda-prob 0.25 --rism-adain-prob 0.20 --rism-fda-beta 0.02`.
- **KD Arms:**
  - `iter16a_s2` (Colab A100 `iter16a-s2-a100`, HF `checkpoints/iter16a_s2/`): `--kd-hw-scale 0.0`, `--kd-prob 0.5`, `--kd-stop-frac 0.65`, `--kd-temp 1.5`, `--kd-teacher-ce-cap 1.5`.
  - `iter16a_kdhw` (Local RTX 4080 SUPER, `D:\tmp\iter16a_kdhw`): identical except `--kd-hw-scale 0.5` to test whether Iter 14's stronger HW teacher (`0.265 / 0.245`) accelerates HW ordering recovery.

## 3. Milestone Evaluation & Stop Gates (`tmp-train/mvd/iter_gates.py`)

Milestones saved at `2k, 4k, 8k, 12k, 16k, 24k`. Formal `suite31_hw` + NorthStar v0.2 evaluations (with honest Rust `bekern2musicxml` export + `decode_flags.py` truncation flags + `NC` INCONCLUSIVE guard) run at `8k`, `16k`, and `24k` on idle GPU only.

| Step | Gate Metric | Threshold | Severity | Rationale |
| ---: | :--- | :--- | :---: | :--- |
| **8,000** | `printed_clean.decode_ok_rate` | `>= 0.99` | **STOP** | Decode health |
| **8,000** | `printed_clean.note_f1_mean` | `>= 0.92` | **STOP** | Must not regress printed (Iter 15 `0.940`) |
| **8,000** | `hw_clean.note_f1_mean` | `>= 0.20` | **STOP** | Must not fall below Iter 15 64k (`0.209`) |
| **8,000** | `hw_clean.tok_lcs_mean` | `>= 0.30` | WARN | Ordering signal starts moving (`0.290` base) |
| **8,000** | `hw_clean.note_hr_ratio_mean` | `[0.70, 1.30]` | WARN | Truncation / hallucination balance |
| **8,000** | `train.no_divergence` | `>= 1.0` | **STOP** | Loss sign / NaN tripwire |
| **16,000** | `printed_clean.note_f1_mean` | `>= 0.935` | **STOP** | Printed ceiling held |
| **16,000** | `hw_clean.note_f1_mean` | `>= 0.26` | **STOP** | Must reach Iter 14 @ 16k HW (`0.265`) |
| **16,000** | `hw_clean.tok_lcs_mean` | `>= 0.38` | **STOP** | Ordering collapse must close (`0.29 -> >=0.38`) |
| **16,000** | `hw_clean.tok_f1 - tok_lcs` | `<= 0.40` | WARN | TokF1-LCS gap (Iter 15 `0.468`) |
| **16,000** | `all45_clean.note_f1_mean` | `>= 0.74` | WARN | All-45 progress vs Iter 15 (`0.7125`) |
| **16,000** | `hw_photo.note_f1_mean` | `>= 0.24` | WARN | Photo HW vs Iter 15 (`0.224`) |
| **16,000** | `train.no_divergence` | `>= 1.0` | **STOP** | Loss sign / NaN tripwire |
| **24,000** | `printed_clean.note_f1_mean` | `>= 0.94` | WARN | Printed parity/gain |
| **24,000** | `hw_clean.note_f1_mean` | `>= 0.32` | **STOP** | Below `0.32` at 24k => recipe, not steps, is the limit |
| **24,000** | `all45_clean.note_f1_mean` | `>= 0.78` | WARN | All-45 target |
| **24,000** | `train.no_divergence` | `>= 1.0` | **STOP** | Loss sign / NaN tripwire |

## 4. Decision Policy

- **STOP trip at 8k or 16k:** Halt run immediately (no 64k burn), run `learn-from-suite31` + `learn-from-northstar` forensic loops, and iterate into `iter16b` (measure-aligned ordering loss + v0.9+ compact-scale `hw-score-sim` + `modelfree_slicer` real-HW expansion).
- **PASS through 24k:** Compare `iter16a_s2` vs `iter16a_kdhw` apples-to-apples on `suite31_hw` + NorthStar v0.2, write `OUTCOME.md`, and promote the winner as the Iter 16b warm-start.
