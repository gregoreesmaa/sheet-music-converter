# PLAN — EXP-U09: Frozen Ref-Model CoordKey Visual-Monotonicity Reward + Multi-View Consensus RLVR & 4-Gate ReST^EM (`2026-12-04T03-45-exp-u09-coordkey-visalign-mv-restem`)

- **Experiment ID:** `EXP-U09` (`2026-12-04T03-45-exp-u09-coordkey-visalign-mv-restem`)
- **Tier:** Tier 3 — Next-Gen Label-Free RLVR / ReST^EM Beyond Syntax (**10-min diagnostic gate READY NOW**)
- **Status:** `PLANNED (READY — 10-min Gate)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** Phase 0 (10-min Pearson `r >= 0.60` gate): `suite31_hw` + `EXP-L1 400` / `iter23_s2 2k` (READY NOW); Phase 1 (RLVR / ReST^EM): `iter23_s2 2k` EMA

## 1. Hypothesis & Mechanism

During GRPO/RLVR, the frozen reference model (`ref_model`) ALREADY executes a forward pass on every rollout to compute the KL penalty — and its `CoordKey` cross-attention maps encode exact 2D `(x, y)` ink coordinates for every emitted musical event at **zero extra forward-pass cost**. **EXP-U09** harvests this free internal visual grounding signal alongside multi-view invariance:
1. **Frozen `ref_model` `CoordKey` Visual-Monotonicity & Ink-Grounding Reward (`r_vis_align`, 0 extra forward pass):** From `ref_model`'s cross-attention weights, compute each emitted measure/event's expected `(x_t, y_t)` centroid and score: (a) **left-to-right x-monotonicity** within each system (penalizing hallucinations, loops, and skipped beats), (b) **system-band y-coherence**, and (c) **ink-grounding mass** (attention peaking on actual foreground ink rather than blank margins).
2. **Multi-View Cross-Rollout Consensus RLVR (`r_mv_cons`):** Sample `G = 6` rollouts across **3 photometrically/geometrically perturbed views** (`2` rollouts/view) of the same unlabeled HW page and reward cross-view symbolic agreement (forcing the policy to converge on view-invariant notation rather than view-specific hallucinations).
3. **4-Gate ReST^EM Iterative Self-Improvement:** Over `2–3` outer rounds, harvest top rollouts passing all 4 independent gates — **(1) `mscz-rs` bar-math**, **(2) multi-view consensus**, **(3) `r_vis_align` threshold**, and **(4) music-theoretic violation floor** — and fine-tune with SFT + RLVR.

**Expected Impact:** Zero-overhead visual grounding + multi-view RLVR/ReST^EM, projecting **`+8–15 pp` HW F1** over `2–3` rounds.

## 2. Platform Chosen & Rationale

- **Phase 0 (Mandatory 10-Min Diagnostic Gate):** **Local RTX 4080 SUPER** (`~10 min`, `$0`) — measure Pearson correlation $r(r_{\text{vis\_align}}, \text{GT Note F1})$ on `suite31_hw` `HW11_valid` rollouts.
- **Phase 1 (Multi-View RLVR + 4-Gate ReST^EM):** **Colab H100 -> A100** (`~6–10 h` per round, `~85–110 CU`, strictly zero L4 fallback).

## 3. Identifiers for Follow-Up Queries

- **Local Phase-0 Gate Dir:** `D:\tmp\exp-u09-visalign-gate\`
- **Colab Session (Phase 1):** `exp-u09-visalign-restem`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u09-coordkey-visalign-mv-restem.json`
  - Phase-0 correlation JSON: `evals/2026-12-04T03-45-exp-u09-visalign_phase0_pearson.json`
  - Checkpoints: `checkpoints/exp_u09_visalign_restem/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u09-coordkey-visalign-mv-restem_eval.json`

## 4. Required Training & Eval Data

- **Phase 0 Gate Data:** `suite31_hw` `HW11_valid` (`clean` + `photo`) + `G=6` rollouts from `EXP-L1 400` / `iter23_s2 2k`.
- **Phase 1 RLVR / ReST^EM Data:** `datasets/exp_l2b/exp_l2b_labeled_curriculum.tar` + `datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` + commercial-allowlist RISM HW shards (`0` eval overlap, `0` `CC-BY-NC`).

## 5. Exact Launch Command & Hyperparameters

```powershell
# Phase 0 (10-min MANDATORY gate): Pearson r(r_vis_align, GT Note F1) >= 0.60
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u09_visalign_gate.py `
  --ckpt D:\tmp\exp-l1-400\step_000400.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --num-rollouts 6 --views 3 `
  --out-dir D:\tmp\exp-u09-visalign-gate

# Phase 1 (ONLY if Phase 0 passes r >= 0.60): Multi-View RLVR + 4-Gate ReST^EM
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_grpo_rlvr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --dr-grpo --group-size 6 --mv-views 3 `
  --vis-align-reward-weight 0.35 --mv-cons-reward-weight 0.30 `
  --restem-rounds 2 --steps-per-round 600 `
  --bf16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u09-visalign-restem
```

## 6. 5-Minute Checkpointing & Resume Plan

- `--save-every-minutes 5.0` atomic `.tmp` → `os.replace`; Colab launcher pushes every round's 4-gate harvested ReST^EM shard and rolling/milestone checkpoints (`200/400/600`) to HF `checkpoints/exp_u09_visalign_restem/` with automatic HF resume on startup.

## 7. Evaluation Gate & Decision Tree

- **Phase 0 Kill Gate (HARD, 10 min):** Pearson $r(r_{\text{vis\_align}}, \text{GT Note F1}) \ge 0.60$ on `HW11_valid` AND `0` extra forward-pass wall-clock overhead (`<= +3%` step time). **If Phase 0 fails (`r < 0.60`), DO NOT launch Phase 1!**
- **PROMOTE (Phase 1):** Round 1 beats `NS 54.86` with `HWM >= +3.5 Q`, `CFR_HWM` non-regressing, and `4/4` v0.2 & `24/24` v0.3 NC PASS → proceed to Round 2–3 ReST^EM and promote winner to champion.
- **ITERATE:** Phase 0 lands `r ∈ [0.45, 0.59]` → restrict attention pooling to mid-to-late decoder cross-attention layers (`layers 6..10`) where `CoordKey` localization is sharpest, then re-test Phase 0.
- **DISCARD:** Phase 0 `r < 0.45` OR Round 1 exhibits cross-view mode collapse (all 3 views agree on truncated/empty bars) → discard and rely on `EXP-U08` external pixel grounding.
