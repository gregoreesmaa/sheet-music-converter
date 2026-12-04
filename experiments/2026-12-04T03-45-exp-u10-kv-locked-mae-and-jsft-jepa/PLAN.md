# PLAN — EXP-U10: Decoder-K/V-Locked Upstream LoRA MAE + Joint SFT Identity-Anchored DeepStack I-JEPA (`2026-12-04T03-45-exp-u10-kv-locked-mae-and-jsft-jepa`)

- **Experiment ID:** `EXP-U10` (`2026-12-04T03-45-exp-u10-kv-locked-mae-and-jsft-jepa`)
- **Tier:** Tier 4 — Safe Visual SSL & Structural Aux (Solving `EXP-SSL-01`'s $O(d)$ Rotation Drift)
- **Status:** `PLANNED (QUEUED)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** `iter23_s2 2k` EMA checkpoint (or `EXP-L1 400` for Phase-0 25-min zero-shot anti-rotation proof)

## 1. Hypothesis & Mechanism

Earlier visual SSL (`EXP-SSL-01`) degraded OMR because pure SSL objectives (MAE / I-JEPA) are invariant to arbitrary orthogonal rotations $R \in O(d)$ of the encoder's output feature space — silently misaligning the encoder from the pretrained decoder's cross-attention `K/V` projections! **EXP-U10** provably breaks $O(d)$ rotation symmetry in two stages:
1. **Phase 0 — Decoder-K/V-Locked Upstream LoRA MAE (`KV-Locked MAE`, 25-min A100 zero-shot proof):** Freeze the entire decoder AND the encoder's final projection into decoder `K/V` space; train only **upstream encoder LoRA adapters** on masked-patch reconstruction of unlabeled archival HW pages while imposing a **strictly convex identity-anchor L2 loss** on unmasked visible tokens against the frozen base encoder. **Zero-shot proof:** evaluate the adapted encoder directly with the *untouched* frozen decoder (`0` SFT steps!) — it MUST achieve **`NS >= 52.0` zero-shot** before any SFT!
2. **Phase 1 — Joint SFT Identity-Anchored DeepStack I-JEPA (`J-SFT-JEPA` + `W2S-RouteDistill`):** Co-train supervised OMR (`iter23` manifest) jointly with **DeepStack I-JEPA** latent prediction on unlabeled archival HW pages + **visible-token L2 identity anchor** + **`W2S-RouteDistill`** (matching `InkTokenRouter` saliency maps between weak and strong views of unlabeled HW).

**Expected Impact:** Solves `EXP-SSL-01` rotation drift mathematically and unlocks massive unlabeled visual pretraining on `185 GB` of raw HW scans, projecting **`+4–7 pp` HW F1**.

## 2. Platform Chosen & Rationale

- **Phase 0 (25-min Zero-Shot Anti-Rotation Proof):** **Colab A100 (BF16)** (`~25 min`, `~4 CU`) or **Local RTX 4080 SUPER** (`~45 min`, `$0`).
- **Phase 1 (Joint `J-SFT-JEPA` 4k Proxy):** **Colab A100 (BF16)** (`~3.5 h`, `~34 CU`).

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-u10-kvlocked-jepa-a100`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u10-kv-locked-mae-and-jsft-jepa.json`
  - Checkpoints: `checkpoints/exp_u10_kvlocked_jepa/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u10-kv-locked-mae-and-jsft-jepa_eval.json`

## 4. Required Training & Eval Data

- **Unlabeled HW Pool:** `5,707+` commercial-allowlist RISM archival HW pages (`0` `CC-BY-NC`, `0` BnF Gallica, `0` eval overlap).
- **Labeled Anchor Mix (Phase 1):** `iter23` labeled full-page manifest (`80%` supervised SFT + `20%` unlabeled `J-SFT-JEPA` + `W2S-RouteDistill`).
- **Baseline Checkpoint:** `EXP-L1 400` (`NS 54.86`) for Phase-0 zero-shot proof; `checkpoints/iter23_s2/milestones/step_002000_ema.pt` for Phase 1.

## 5. Exact Launch Command & Hyperparameters

```powershell
# Phase 0 (25-min A100 proof): KV-Locked Upstream LoRA MAE -> MUST pass zero-shot NS >= 52!
.\.venv\Scripts\python.exe -u tmp-train/mvd/exp_u10_kv_locked_mae.py `
  --init-from D:\tmp\exp-l1-400\step_000400.pt `
  --unlabeled-hw-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --lora-rank 8 --freeze-decoder --freeze-enc-kv-proj `
  --mask-ratio 0.50 --vis-token-l2-anchor 1.0 `
  --steps 600 --bf16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u10-phase0-kvmae

# Phase 1 (ONLY if Phase 0 passes zero-shot NS >= 52): Joint SFT + DeepStack I-JEPA + W2S-RouteDistill
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --unlabeled-hw-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --jepa-frac 0.20 --jepa-weight 0.25 --jepa-vis-l2-anchor 0.50 `
  --w2s-route-distill-weight 0.15 `
  --steps 4000 --bf16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u10-jsft-jepa
```

## 6. 5-Minute Checkpointing & Resume Plan

- `--save-every-minutes 5.0` atomic `.tmp` → `os.replace`; Colab launcher syncs rolling checkpoints to HF `checkpoints/exp_u10_kvlocked_jepa/` every `10–15 min` and auto-resumes on restart.

## 7. Evaluation Gate & Decision Tree

- **Phase 0 Anti-Rotation Kill Gate (HARD, 25 min):** Evaluating the Phase-0 `KV-Locked MAE` checkpoint **zero-shot** (zero SFT steps!) on NorthStar v0.2 MUST score **`NS >= 52.0`** (proving encoder-decoder `K/V` manifold alignment is preserved, unlike `EXP-SSL-01`). **If zero-shot `NS < 52.0`, STOP immediately — do not run Phase 1!**
- **PROMOTE (Phase 1):** `HW11_valid` improves `>= +2.5 pp` OR `HWM >= +3.0 Q` over `iter23_s2` control with `<= -0.5 pp` PR drift and `100%` NC PASS → integrate `J-SFT-JEPA + W2S-RouteDistill` into `iter24`.
- **ITERATE:** Phase 0 passes (`NS >= 52.0`) and Phase 1 gains `+1.0..+2.4 pp` → scale unlabeled HW pool from `5k` to `50k` pages from `mega_corpus_200gb`.
- **DISCARD:** Phase 0 fails zero-shot `NS < 52.0` OR Phase 1 gains `< +1.0 pp` → close visual SSL track and focus GPU budget on Tiers 1–3.
