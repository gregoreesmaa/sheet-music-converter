# PLAN — `EXP-V3-05`: Visual-Evidence-Gated Cross-Attention Residual + Counterfactual-Ink SFT

- **Experiment ID:** `2026-12-06T13-29-exp-v3-05-visual-gated-xattn-counterfactual` (`EXP-V3-05`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` (independent; ready to launch on next free Colab A100 slot)
- **Baseline Commit SHA:** `5607901` (`origin/master`)
- **Baseline / Init Checkpoint (`--init-from`):** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (zero-init gate warm-start; matched 3,000-step A100 control continues `iter26b_s2 4k -> 7k` on identical data/schedule without the gate or counterfactual/smudge corruption)

---

## 1. Architectural & Data Design (Single Variable Isolated)

### 1.1 Why `EXP-RM-01..03` Failed & Why Precision-Weighted Gating Solves It
`EXP-RM-01..03` (`progress.md`) proved that vision-free symbolic/music-theory priors cannot be used as unconditional verifiers:
- `EXP-RM-01` (LM) rewarded diatonic simplification over faithful transcription.
- `EXP-RM-02` (discriminative RM) failed Tier-2 (`within_page_rho = +0.1635 < 0.40`) and Tier-3 LOPO (`-6.77 pp` vs `struct_only`).
- `EXP-RM-03` (cross-staff dissonance probe) found all `16/16` dissonance features negatively correlated (`partial_rho = -0.001..-0.484`, `20c_21c -0.86..-7.10 pp`) because better OMR recovers real accidentals and chromatic polyphony.

In `tmp-train/mvd/uni_omr_v2.py`, `GQADecoderLayer.forward` (lines 3772–3880) currently sums self-attention and cross-attention residuals with fixed unit weights (`x = x + drop(sa_out); x = x + drop(ca_out)`), giving the decoder no explicit precision-weighted switch between bottom-up ink evidence and top-down sequence prior.

### 1.2 Visual-Evidence-Gated Residual in `GQADecoderLayer`
- **Config flag (default `False` for 100% backward compatibility):** `use_visual_evidence_gate: bool = False` on `UniOMRv2Config` (`pro200m` / `iter15_pro200m`: `d_model=768`, `n_heads=12`, `n_dec_layers=12`, `yoco_cross_banks=(0, 3, 7)`).
- **Exact Mechanism (applied across all 3 `GQADecoderLayer.forward` paths: `return_bank_state`, `use_cache`, and standard):**
  1. Compute `sa_out = self.self_attn(self.norm1(x), ...)` and `ca_out = self.cross_attn(self.norm2(x + self.drop(sa_out)), memory, ...)` (keeping pre-norm cross-attention query alignment identical at init).
  2. Extract two per-token visual-evidence statistics from cross-attention:
     - **`ent(xattn_t)`:** Cross-attention sharpness/entropy summary. **SDPA / VRAM Constraint:** Never materialize full `(B, H, T, K)` FP32 attention weights during training (would break FlashAttention-2/CUTLASS SDPA and OOM at `T=4096, K=6144`). Compute `ent(xattn_t)` via a detached/chunked low-memory entropy pass (`chunk_t=256`, `torch.no_grad()` on `Q_norm @ K_norm^T / sqrt(d)` returning only per-head scalar entropy `(B, T, H)`) OR an SDPA-native proxy (per-head output norm ratio `||ca_out_h|| / (||v_rms|| + eps)` + query-key sharpness), verified in the 20-step perf gate to add `< 5%` step-time overhead and remain ONNX/WebGPU-exportable.
     - **`||xattn_out_t||`:** Per-token (or per-head) L2 norm of `ca_out` (`(B, T, 1)` or `(B, T, H)`).
  3. Compute the visual-evidence gate:
     $$\alpha_t = \sigma\!\left(W_{\text{vg}}\bigl[\mathrm{ent}(\mathrm{xattn}_t),\; \|\mathrm{xattn\_out}_t\|\bigr] + b_{\text{vg}}\right) \in (0, 1)$$
     - **Zero-Init Identity Warm-Start:** Initialize `W_vg = 0`, `b_vg = -4.0` (so `1 - α_t = 1 - σ(-4.0) ≈ 0.982`, or `b_vg = +4.0` with `sa_weight = α_t`), guaranteeing step-0 forward parity with `iter26b_s2 step_004000_ema.pt` (`|delta_logits| < 1e-2`).
     - **Gated Residual Update:**
       $$x \leftarrow x_{\text{in}} + (1 - \alpha_t)\,\mathrm{drop}(\mathrm{sa\_out}) + \mathrm{drop}(\mathrm{ca\_out})$$
       High visual certainty (low `ent(xattn_t)`, high `||xattn_out_t||`) drives `α_t -> 1` (throttling the self-attention LM prior so crisp accidentals/chromaticism are read verbatim); smudged/occluded ink (high `ent(xattn_t)`, low `||xattn_out_t||`) drives `α_t -> 0` (admitting full top-down musical context).
  4. **Overhead:** `< 500` parameters across all 12 decoder layers (`< 0.001M`), `0%` KV-cache RAM overhead, zero changes to `QATInt4ControllerV2` targets.

### 1.3 Counterfactual-Ink + Masked-Ink Denoising SFT (`10% + 10%` Online Data Mix)
Applied online in the training dataloader (`tmp-train/mvd/train_uni_v2.py`) exclusively to the treatment arm, with `0%` leakage into validation/eval packs:
1. **10% Crisp-Ink Valid Random-Accidental Counterfactuals (`--counterfactual-accidental-prob 0.10`):**
   - On clean/crisp synthetic & engraved training pages (never on real archival HW or `neg_control`), sample a subset of eligible pitched notes and pair **synchronized visual + bekern accidental swaps** (`#`, `-`, `n` with valid accidental syntax and re-rendered/composited crisp accidental glyphs matching exact staff-space coordinates) so harmonic expectation disagrees with the crisp ink.
   - Pre-launch unit test (`pytest`): verify `100%` of counterfactual bekern sequences compile cleanly through `assembly-serialize bekern2musicxml` and pass visual eyeball QA (crisp glyph alignment, zero overlap artifacts).
2. **10% Localized Smudge-Occlusion Dropout (`--ink-smudge-dropout-prob 0.10`):**
   - Apply 1–3 localized anisotropic ink-smudge / Gaussian-wipeout / paper-patch occlusion blobs (`~1.5–4%` of active ink area, strictly within staff bands) to the input image while leaving the ground-truth `bekern-full` target intact.
   - Forces the model to raise `(1 - α_t)` and rely on `self_attn` musical context *specifically* when ink is destroyed.

---

## 2. Platform, Budget & Query Identifiers

- **Platform Chosen:** **Google Colab A100 (40 GB, BF16 native)** — zero L4 fallback.
  - *Rationale:* `pro200m` + `aniso_patch_merger` (`6144` mem tokens) trains at `~0.30–0.33 steps/s` on A100 40 GB (`~2.6–2.9 h` for `3,000` steps, `~18–20 CU` per arm; `~36–40 CU` total if control is also run fresh, or `~18–20 CU` if compared against `iter26b_s2 4k -> 6k` + matched 1k extension).
- **Identifiers for Follow-Up Queries (populate immediately upon launch):**
  - **Colab Session:** `exp-v3-05-slot` (`.\.venv\Scripts\colab.exe status -s exp-v3-05-slot`)
  - **Local Staging / Spec:** `D:\tmp\colab-exp-v3-05\run_spec_exp_v3_05.json`
  - **Local Eval Outputs:**
    - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_05_3k\report.json`
    - `D:\tmp\uni-omr-suite31-ood\exp_v3_05_3k\report.json`
  - **Hugging Face (`gregoreesmaa/sheet-music-converter-omr`):**
    - Checkpoints: `checkpoints/exp_v3_05_visual_gated_xattn/latest/` & `milestones/step_{001000,002000,003000}_ema.pt`
    - Run ledger: `runs/exp_v3_05_visual_gated_xattn.json`
    - Evals: `evals/exp_v3_05_visual_gated_xattn_northstar_v03.json`, `evals/exp_v3_05_visual_gated_xattn_suite31_hw.json`

---

## 3. Required Training & Eval Data

- **Training Dataset:** Exact `iter26b_s2` strict `VARIANCE.md v4` corpus (`datasets/iter26_shards/`, `43,722` `bekern-full` rows, `stratified-preset=v11_iter26`, `max-image-repeats=7`, `EXP-U02` `real-substrate-prob=0.40`).
  - **License Confirmation:** 100% permissive / commercial-clean allowlist; ZERO `CC-BY-NC` (`cvc-muscima`), ZERO BnF Gallica (`debussy-omr`), ZERO `openewld` copyright risk, ZERO eval overlap.
- **Warm-Start Checkpoint:** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (HF Private Hub; `strict=False` loading for the zero-init visual-evidence gate parameters only; assert `missing_keys` contains *only* `*.visual_gate.*` and `unexpected_keys == []`).
- **Evaluation Benchmarks (Mandatory):**
  - **OMR-NorthStar v0.3 (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json`. Must log `NS`, `HWM`, `CFR_HWM`, `20c_21c`, **accidental F1** (and Debussy/chromatic piece breakdown), `CDR`, `RWP`, `ALS`, `24/24 NC`, and assert `rust_pages == n_pages`.
  - **`suite31_hw` (`90p`, 31 printed + 14 real HW, clean & photo):** `suite31_hw_manifest.json`. Must log `PR`, `HW11_valid` (clean/photo), `HW14`, `All42_valid`, and `DecOK`.

---

## 4. Exact Pre-Launch Perf Gate, Launch & Resume Commands

### 4.1 Pre-Launch Code & Unit-Test Gate (Local CPU, 0 CU)
Before launching on Colab A100:
1. Implement `use_visual_evidence_gate` in `tmp-train/mvd/uni_omr_v2.py` + online counterfactual-accidental (`0.10`) & smudge-occlusion (`0.10`) augmentations in `tmp-train/mvd/train_uni_v2.py`.
2. Run unit tests verifying: (a) zero-init forward parity (`|logits_gated - logits_base| < 1e-2`), (b) gradient flow into `W_vg, b_vg`, (c) `return_bank_state` / `use_cache` / uncached path parity, (d) `100%` Rust `bekern2musicxml` compile on counterfactual samples, (e) ONNX export smoke check.
3. Commit & push to `origin master` before launching GPU training.

### 4.2 Mandatory 20-Step Perf Gate (Colab A100)
Activate `.agents/skills/optimize-training-perf/SKILL.md`: run a 20-step perf gate on A100 before committing to the 3,000-step run, verifying `GPU util >= 85%`, `data-wait <= 15%`, finite BF16 loss, peak VRAM `< 36 GB`, and steady-state `steps/s` within `<= 5%` of `iter26b_s2` control (`~0.30 steps/s`).

### 4.3 Training Command (3,000-Step A100 Proxy, Treatment Arm)
```bash
python -u tmp-train/mvd/train_uni_v2.py \
  --preset iter15_pro200m \
  --aniso-patch-merger \
  --bekern-full \
  --max-mem-tokens 6144 \
  --init-from /content/work/init/step_004000_ema.pt \
  --manifest /content/work/data/manifest_iter26.jsonl \
  --stratified-preset v11_iter26 \
  --max-image-repeats 7 \
  --real-substrate-prob 0.40 \
  --dynamic-routing --max-keep-ratio 0.75 --saliency-loss-weight 0.10 \
  --pseudo-struct-rkl-weight 0.25 --pseudo-struct-rkl-temp 1.0 \
  --use-sys-y-aux --sys-y-loss-weight 0.25 \
  --use-sys-count-aux --sys-count-loss-weight 0.15 \
  --no-use-staff-seg-aux --staff-seg-loss-weight 0.0 \
  --bd3-repair-weight 0.0 --stroke-hog-weight 0.0 --mtp-loss-weight 0.0 \
  --label-smoothing 0.0 --cass-prob 0.0 --cass-batch-prob 0.0 \
  --state-token-loss-weight 1.0 --expr-token-loss-weight 1.0 --struct-token-loss-weight 3.0 \
  --text-aux-loss-weight 0.25 --tok-dropout 0.12 \
  --use-visual-evidence-gate \
  --counterfactual-accidental-prob 0.10 \
  --ink-smudge-dropout-prob 0.10 \
  --steps 3000 --warmup-steps 150 --wsd-decay-frac 0.20 \
  --muon-lr 1.5e-4 --lr 1.0e-4 \
  --gpu-ema-decay 0.995 --gpu-ema-every 2 \
  --milestones 1000,2000,3000 \
  --save-every-minutes 5.0 \
  --bf16 \
  --out-dir /content/work/out/exp_v3_05
```
*(Note: `--gpu-ema-decay 0.995 --gpu-ema-every 2` avoids the short-proxy EMA lag trap documented in `running-an-experiment/SKILL.md`; at `3,000` steps = `1,500` EMA updates, `0.995^1500 = 5.4e-4`. Matched control arm runs the exact same command WITHOUT `--use-visual-evidence-gate`, `--counterfactual-accidental-prob`, or `--ink-smudge-dropout-prob`.)*

### 4.4 5-Minute Checkpointing & Ephemeral-VM HF Auto-Resume (MANDATORY)
- `--save-every-minutes 5.0` writes atomic `.tmp -> os.replace` checkpoints for both RAW (`uni_omr_v2_latest.pt`) and EMA (`uni_omr_v2_latest_ema.pt`).
- Remote Colab wrapper syncs `latest/` to HF Private Hub (`checkpoints/exp_v3_05_visual_gated_xattn/latest/`) every `10–15 min` plus on `SIGTERM` / clean exit, and pushes `milestones/step_{001000,002000,003000}_ema.pt` immediately upon creation.
- **Resume after preemption:** Re-launch the same Colab launcher; startup checks HF `checkpoints/exp_v3_05_visual_gated_xattn/latest/` and passes `--resume /content/work/out/exp_v3_05/uni_omr_v2_latest.pt` automatically.

### 4.5 Local Evaluation Commands (RTX 4080 SUPER, 0 CU)
Compare both `step_003000_ema.pt` AND `uni_omr_v2_latest.pt` (RAW) to confirm zero EMA lag, plus inspect logged gate activations `α_t` on crisp Debussy pages vs smudged HW pages:
```powershell
# 1. NorthStar v0.3 (261p, 24/24 NC)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_northstar_runner.py `
  --ckpt D:\tmp\exp-v3-05-milestones\step_003000_ema.pt `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_05_3k `
  --no-strict-validate

# 2. suite31_hw (90p: 31 PR + 14 HW, clean & photo)
.\.venv\Scripts\python.exe -u tmp-train\mvd\eval_uni_suite31.py `
  --ckpt D:\tmp\exp-v3-05-milestones\step_003000_ema.pt `
  --manifest suite31_hw_manifest.json `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_v3_05_3k `
  --bf16 --no-cudnn
```

---

## 5. Evaluation Gate & Hard Decision Tree

Compare `EXP-V3-05` (`step_003000_ema.pt`) apples-to-apples against the matched 3k control (`baseline`) on `NorthStar v0.3` (`HWM`, `20c_21c`, accidental F1, `CFR_HWM`, `NS`, `24/24 NC`) and `suite31_hw` (`HW11_valid` clean/photo):

| Verdict | Hard Condition | Mandatory Action |
|---|---|---|
| **`PROMOTE`** | **`HWM >= baseline + 2.0`** AND **`20c_21c >= baseline + 2.0`** (with accidental F1 improving and **zero regression** on Debussy / chromatic pieces) AND **`NS >= baseline + 1.5`** (with `24/24 NC PASS` and `rust_pages == n_pages`) | Promote `use_visual_evidence_gate` + Counterfactual-Ink/Smudge SFT into the default flagship recipe (`iter28+`), export ONNX/WebGPU sanity check, update `todo.md` & `progress.md`, and run `learn-from-northstar` + `learn-from-suite31`. |
| **`ITERATE`** | Crisp-ink counterfactuals measurably improve `20c_21c` accidental F1 (and Debussy/chromatic accuracy) while smudge-occlusion dropout or gate temperature/placement needs tuning (e.g., `20c_21c >= +1.0` but `HWM` or `CFR_HWM` lags due to over-aggressive smudge corruption) | Immediately write `OUTCOME.md`, diagnose gate `α_t` distributions on crisp vs smudged pages, and queue a single-variable follow-up (`depends_on: ["2026-12-06T13-29-exp-v3-05-visual-gated-xattn-counterfactual"]`) tuning smudge probability/area or gate input features. |
| **`DISCARD`** | **`HWM < baseline + 0.5`** AND **`20c_21c < baseline + 0.5`** (or `NC < 24/24` / severe Debussy regression / `> 10%` decode slowdown) | Prune HF `checkpoints/exp_v3_05_visual_gated_xattn/`, keep `use_visual_evidence_gate=False` (or revert cleanly), write `OUTCOME.md`, and close the visual-gated xattn branch cleanly. |
