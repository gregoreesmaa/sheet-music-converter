# PLAN — EXP-U11: Ink-Routed Unbalanced Sinkhorn OT UDA + Semantic-Locked Residual Ink Refiner (`2026-12-04T03-45-exp-u11-ink-sinkhorn-uda-and-cut-refiner`)

- **Experiment ID:** `EXP-U11` (`2026-12-04T03-45-exp-u11-ink-sinkhorn-uda-and-cut-refiner`)
- **Tier:** Tier 4 — Safe Visual SSL & Structural Aux (Feature-Space & Pixel-Space UDA)
- **Status:** `PLANNED (QUEUED)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** `iter23_s2 2k` EMA checkpoint; `InkTokenRouter` token masks; commercial-allowlist unlabeled HW pool

## 1. Hypothesis & Mechanism

Naive feature alignment (MMD/DANN) smears ink foreground tokens into background paper tokens and pulls well-calibrated synthetic features off the decoder's manifold, while unconstrained pixel-space CUT/CycleGAN (`train_cut_rism.py` v1) hallucinates or shifts noteheads by `> 2 px`, corrupting pitches. **EXP-U11** solves both failure modes in two phased arms:
1. **Phase 1 — Ink-Routed Unbalanced Sinkhorn OT + Background CORAL + Target-Anchored `MixStyle2d` (3h proxy):**
   - Route encoder tokens through `InkTokenRouter` to separate **foreground ink tokens** from **background paper tokens**.
   - Align foreground real-HW ink tokens $Z_{\text{real}}^{\text{ink}}$ toward synthetic-HW ink tokens using **Unbalanced Sinkhorn Optimal Transport** with **`stop_grad(Z_sim)`** (pulling real-HW features *onto* the decoder-aligned synthetic manifold, never distorting the supervised synthetic manifold!).
   - Align background paper tokens with lightweight **CORAL** (second-order covariance matching) + **Target-Anchored `MixStyle2d`** (mixing real-HW channel statistics into synthetic feature maps).
2. **Phase 2 — Semantic-Locked Residual Ink Refiner (`train_cut_rism.py` v2):** Only if Phase 1 confirms large residual pixel-level gap, train a bounded residual ink refiner with two hard anti-hallucination gates: **`<= 0.75 px` optical-flow / centroid drift** AND **`<= 2.0%` frozen-`UniOMR` edit-distance drift** on translated synthetic pages.

**Expected Impact:** Directly closes the encoder feature & ink-stroke domain gap without poisoning labels, projecting **`+4–8 pp` HW F1**.

## 2. Platform Chosen & Rationale

- **Phase 1 (`3h` proxy):** **Local RTX 4080 SUPER (BF16, `--no-cudnn`)** (`~3 h`, `$0`) or **Colab A100** (`~1.5 h`, `~14 CU`).
- **Phase 2 (Conditional `train_cut_rism.py` v2):** **Local RTX 4080 SUPER** (`~4 h`, `$0`).

## 3. Identifiers for Follow-Up Queries

- **Local Run Dir:** `D:\tmp\mvd-runs\exp-u11-ink-sinkhorn-uda\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u11-ink-sinkhorn-uda-and-cut-refiner.json`
  - Checkpoints: `checkpoints/exp_u11_ink_sinkhorn_uda/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u11-ink-sinkhorn-uda-and-cut-refiner_eval.json`

## 4. Required Training & Eval Data

- **Labeled Anchor Mix:** `iter23` labeled full-page manifest (`85%` supervised steps + `15%` paired real-HW/synth-HW UDA batches).
- **Unlabeled Real HW Pool:** `5,707` commercial-allowlist RISM HW pages (`0` `CC-BY-NC`, `0` BnF Gallica, `0` eval overlap).
- **Baseline Checkpoint:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt`.

## 5. Exact Launch Command & Hyperparameters

```powershell
# Phase 1: Ink-Routed Unbalanced Sinkhorn OT (stop_grad Z_sim) + Bg CORAL + Target-Anchored MixStyle2d
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --unlabeled-hw-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --uda-sinkhorn-weight 0.20 --uda-sinkhorn-reg 0.05 --uda-sinkhorn-unbalanced 0.5 `
  --uda-stopgrad-sim --uda-bg-coral-weight 0.10 --target-anchored-mixstyle `
  --steps 2500 --no-cudnn --bf16 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u11-ink-sinkhorn-uda
```

## 6. 5-Minute Checkpointing & Resume Plan

- `--save-every-minutes 5.0` atomic `.tmp` → `os.replace` for both raw & EMA checkpoints; if run on Colab, sync rolling checkpoints every `10–15 min` to HF `checkpoints/exp_u11_ink_sinkhorn_uda/` with HF auto-resume.

## 7. Evaluation Gate & Decision Tree

- **Metrics:** `suite31_hw` (`HW11_valid`, `PR`), NorthStar v0.2 (`NS`, `HWM`, `4/4` NC) & v0.3 (`24/24` NC), plus frozen-encoder Real-vs-Sim RF AUC drop.
- **PROMOTE (Phase 1):** `HW11_valid` improves `>= +2.0 pp` OR `HWM >= +2.5 Q` with `<= -0.5 pp` PR drift and `100%` NC PASS → wire `Ink-Sinkhorn + Target-Anchored MixStyle2d` into `iter24`.
- **ITERATE:** Phase 1 reduces RF AUC `>= 0.10` and gains `+0.8..+1.9 pp` → proceed to Phase 2 (`train_cut_rism.py` v2) enforcing the hard `<= 0.75 px` drift & `<= 2.0%` frozen-`UniOMR` edit-distance gate before generating refined training pages.
- **DISCARD:** Phase 1 gain `< +0.8 pp` OR `PR` regresses `> 1.0 pp` (feature collapse) → discard UDA branch.
