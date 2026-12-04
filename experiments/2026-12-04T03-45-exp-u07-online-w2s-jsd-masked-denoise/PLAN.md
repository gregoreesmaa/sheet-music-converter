# PLAN — EXP-U07: Online Weak->Strong EMA JSD + Joint Visual-Symbolic Masked-Span Denoising (`2026-12-04T03-45-exp-u07-online-w2s-jsd-masked-denoise`)

- **Experiment ID:** `EXP-U07` (`2026-12-04T03-45-exp-u07-online-w2s-jsd-masked-denoise`)
- **Tier:** Tier 2 — Bulletproofed Unlabeled Pseudo-Labeling & Distillation
- **Status:** `PLANNED (QUEUED)`
- **Baseline Commit:** `ad24f75`
- **Dependencies:** `iter23_s2` SFT checkpoint (`step_002000_ema.pt` or `4k` EMA)

## 1. Hypothesis & Mechanism

`UniOMR` still suffers a substantial **HW clean → HW photo** drop (`~6–8 pp` on `suite31_hw` `HW11_valid`), and real phone photos often occlude 1–2 measures with shadows, glare, thumb edges, or ink fade. **EXP-U07** enforces phone-photo invariance and local visual-symbolic resilience directly on unlabeled HW pages without offline pseudo-label staleness:
1. **Online Weak→Strong EMA JSD (`GPUEmaShadow`, `max_p >= 0.85`):** For each unlabeled HW page, feed a **weak view** (clean/lightly-jittered archival scan) to the frozen/EMA teacher (`GPUEmaShadow`, zero extra VRAM via shared EMA shadow) and a **strong view** (`doc-photo-degrade` perspective + shadow + glare + blur + JPEG) to the student. Minimize bounded JSD (`compute_generalized_jsd_loss`) strictly on token positions where teacher confidence `max_p >= 0.85` (ignoring uncertain positions).
2. **Joint Visual-Symbolic Masked-Span Denoising:** Mask `1–2` random interior measure patches (`<= 12%` of total page ink, **strictly preserving the left clef/key/meter header margin**) on the strong view while asking the student to match the unmasked weak-view EMA distribution, forcing contextual harmonic/rhythmic recovery across smudges and glare.
3. **Verified System CutMix:** Splice bar-math-verified system bands across pages to prevent memorization of page-level layouts and strengthen system-boundary transitions.

**Expected Impact:** Cuts the **HW clean → HW photo gap by ~50%**, projecting **`+3–6 pp` HW photo F1**.

## 2. Platform Chosen & Rationale

- **Platform:** **Colab A100 (BF16)** — requires simultaneous weak (no-grad EMA) + strong (grad student) forward passes per unlabeled micro-batch; A100 40/80 GB handles dual-view full-page BF16 batches cleanly without WDDM swapping.
- **Estimated Wall-Clock & Cost:** `~3.5 h` on Colab A100 (`4,000` steps, `~34 CU`).

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-u07-w2s-jsd-a100`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T03-45-exp-u07-online-w2s-jsd-masked-denoise.json`
  - Checkpoints: `checkpoints/exp_u07_w2s_jsd/`
  - Eval JSON: `evals/2026-12-04T03-45-exp-u07-online-w2s-jsd-masked-denoise_eval.json`

## 4. Required Training & Eval Data

- **Labeled Anchor Mix:** `iter23` labeled full-page manifest (`80%` of steps, preserving `neg_control >= 2.0%`).
- **Unlabeled HW Stream:** `5,707` commercial-allowlist RISM HW pages (`datasets/exp_l2b/exp_l2b_unlabeled_real_hw_1500.tar` + expanded `rism_hw` shards; `20%` of steps, zero `CC-BY-NC`, zero eval overlap).
- **Baseline Checkpoint:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt`.

## 5. Exact Launch Command & Hyperparameters

```powershell
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23_s2\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --unlabeled-hw-dir D:\tmp\unlabeled-10k-real\rism_hw `
  --w2s-jsd-frac 0.20 --w2s-jsd-weight 0.35 `
  --w2s-conf-thresh 0.85 --w2s-ema-decay 0.996 `
  --mask-span-max-measures 2 --mask-span-max-ink-frac 0.12 --mask-protect-left-margin-frac 0.12 `
  --verified-sys-cutmix-prob 0.20 `
  --steps 4000 --bf16 --save-every-minutes 5.0 `
  --out-dir D:\tmp\mvd-runs\exp-u07-w2s-jsd
```

## 6. 5-Minute Checkpointing & Resume Plan

- `--save-every-minutes 5.0` atomic `.tmp` → `os.replace` for both raw & `GPUEmaShadow` checkpoints; Colab launcher syncs rolling checkpoints every `10–15 min` to HF `checkpoints/exp_u07_w2s_jsd/` and auto-resumes from HF on startup.
- **20-Step Pre-Launch Perf Gate:** Verify `GPU util >= 85%`, `data-wait <= 15%`, and dual-view step overhead `<= 1.35×` before committing full 4k run.

## 7. Evaluation Gate & Decision Tree

- **Metrics:** `suite31_hw` `HW11_valid` **photo** & **clean→photo gap**, `PR` clean/photo, NorthStar v0.2 (`NS`, `HWM`, `RWP`, `4/4` NC) & v0.3 (`24/24` NC).
- **PROMOTE:** `HW11_valid` photo improves `>= +2.5 pp` (or clean→photo gap narrows `>= 35%`) with `HW11_valid` clean drift `>= -0.5 pp`, `PR` drift `>= -0.5 pp`, and `100%` NC PASS → wire `W2S-JSD + Masked-Span` into `iter24` Stage 2.
- **ITERATE:** Clean→photo gap narrows `20–34%` or `max_p >= 0.85` accepts `< 25%` of HW tokens → sweep `w2s-conf-thresh` (`0.75 vs 0.85`) and ablate `mask-span` vs `cutmix` separately.
- **DISCARD:** `HW11_valid` photo gain `< +1.0 pp` OR EMA self-confirmation collapses HW clean by `> 1.5 pp` → discard online W2S-JSD.
