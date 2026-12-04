# PLAN — EXP-A08: `BD3-MeasureRepair` + `HeaderVerifyHead` (`2026-12-04T09-15-exp-a08-bd3-measure-repair-header-verify`)

- **Experiment ID:** `EXP-A08` (`2026-12-04T09-15-exp-a08-bd3-measure-repair-header-verify`)
- **Tier:** Architecture Track — Fast Frozen-Backbone Bidirectional Repair & Global Header Verification (**FASTEST 25-min A100 Proxy!**)
- **Status:** `PLANNED (READY — Frozen-Backbone Proxy)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** Frozen `iter23_s2` `step_002000_ema.pt` checkpoint (`vocab_size=747`, `bekern-full`, `BD3ReMDMRepairHead` `2.43M` already present in `tmp-train/mvd/uni_omr_v2.py`) + `mscz-rs` CPU measure/header verifier

---

## 1. Hypothesis & Mechanism

Single-pass autoregressive (AR) decoding suffers from **exposure-bias cascades** on handwritten manuscripts: a single misread clef, key signature, meter, or staff count in system 1 poisons every downstream measure (`global_context_drift_pct = 7.45%` on NorthStar v0.3 `iter23_s2_2k`), while a dropped barline or rhythm-bar-excess (`RBE != 0`) triggers rest floods and catastrophic failures (`CFR_HWM = 25.00%`). Meanwhile, `UniOMRv2Net` already carries an inference-capable 2-layer `BD3ReMDMRepairHead` (`2.43M` params, `d_rep=256, n_heads=4, d_ff=512, block_size=32`), but its isolated 32-token non-overlapping blocks cannot see page-global headers or cross-barline context, nor can it fix length mismatches (missing barlines / inserted phantom rests).

**EXP-A08** adds **`+2.10M` new parameters** on top of the **frozen encoder + frozen 12L YOCO-CLA decoder** (zero risk of catastrophic forgetting on printed scores, fastest possible 25-minute A100 proxy):

1. **Upgraded `BD3-MeasureRepair` (`+0.92M` new params over existing `2.43M` `BD3ReMDMRepairHead`):**
   - **Global-Header + `±64` Sliding-Window Bidirectional Self-Attention:** Replace isolated `block_size=32` chunks in `_BD3RepairLayer` (`tmp-train/mvd/uni_omr_v2.py`) with a fused attention mask where every token attends bidirectionally to (a) the page/system global header prefix (`<schema:full>`, `<sys>`, `*clef*`, `*k[...]`, `*M*/*`) AND (b) a `±64`-token local sliding window crossing barline boundaries.
   - **3rd Zero-Init Repair Layer:** Add a 3rd `_BD3RepairLayer` (`n_layers: 2 -> 3`) with zero-initialized output projections (`sa_o_proj`, `ca_o_proj`, `ffn.w_out`) so step-0 behavior is bit-identical to the pretrained 2L repair head.
   - **Span-Edit Head (`{KEEP, EXPAND_+1, DELETE}`):** Lightweight 3-way per-token edit classifier on `out_norm(x)` enabling length-changing repairs (inserting a missing barline/note via `EXPAND_+1` -> `[MASK]` slot, or deleting hallucinated rest-flood tokens via `DELETE`).
   - **Fault-Injected `sample_measure_cascade_views` Training:** Replace random i.i.d. token masking with structured measure-cascade faults inside `bekern_full.compute_is_music_body_mask(tgt_y)`: (i) whole-bar masking, (ii) deleted barlines (`=`) with shifted rhythm, and (iii) injected rest floods (`1r`/`2r`/`4r` bursts), supervising both token reconstruction CE and 3-way `{KEEP, EXPAND_+1, DELETE}` edit labels.
2. **2-Layer Bidirectional `HeaderVerifyHead` (`+1.18M` new params):**
   - Takes the full AR draft sequence embeddings + visual memory `mem_final` through a 2L bidirectional transformer (`d_rep=256, n_heads=4, d_ff=512`) with **full-page hindsight** (seeing all systems and measures simultaneously).
   - Predicts per-staff global headers: **`(clef, key, meter, n_staves)`**.
   - **25% Contrastive Wrong-Header Drafts:** During training, corrupt the draft's header tokens (e.g., treble↔bass/alto clef swap, `±1`–`±3` key fifths shift, `3/4↔4/4` meter swap, `4→3` staff-count drop) on 25% of pages while keeping the true image `mem_final`, forcing the verifier head to rely on visual evidence + full-page musical consistency rather than parroting the draft header.
3. **Closed-Loop Verifier-Gated Inference (`< 8%` wall-clock latency overhead):**
   - **Pass 1:** Standard 1-pass AR draft (existing `greedy_kv` + MTP speculative decode).
   - **CPU Verifier Trigger (`mscz-rs`):** Run fast Rust structural verification on the draft and flag suspect spans where any trigger fires: (a) `RBE != 0` (measure duration mismatch), (b) rest-flood pattern, (c) low token probability, or (d) `HeaderVerifyHead` disagreement with confidence **`P > 0.80`**.
   - **Pass 2 (Conditional, 1–2 parallel repair passes):** Only on flagged pages/spans (zero extra compute on clean printed pages!), run 1–2 parallel `BD3-MeasureRepair` passes (applying `{EXPAND_+1, DELETE}` edits + masked infill / corrected header re-fill).
   - **Strict Monotonic Accept Rule:** Accept the repaired output **if and only if** the CPU `mscz-rs` verifier score strictly improves (fewer `RBE` violations / resolved header disagreement / valid decode) — guaranteeing zero regression on already-valid pages.

---

## 2. Platform Chosen & Rationale

- **Platform:** **Colab A100 40GB/80GB (BF16 native)** (fallback: **Local RTX 4080 SUPER 16GB**, `--bf16 --no-cudnn`).
- **Rationale:** Freezing the entire ConvNeXt + 8L Encoder + 12L YOCO-CLA Decoder means only `4.53M` total head parameters (`2.43M` existing BD3 + `2.10M` new) receive gradients. Encoder memory `mem_final` and AR draft hidden states run under `torch.no_grad()`, cutting backward FLOPs and activation memory by `> 85%`.
- **Estimated Wall-Clock & Cost:** `2,000` steps on Colab A100 ≈ **`~25 minutes`** (`~3–4 CU` on A100); `~55 minutes` on Local RTX 4080 SUPER (`$0`).

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session / Slot:** `TBD on launch` (target: next free Colab A100 slot via `.\.venv\Scripts\colab.exe` or `tmp-train/mvd/run_colab_iter.py`)
- **Local Out Dir (if run locally / pulled artifacts):** `D:\tmp\mvd-runs\exp-a08-bd3-measure-repair-header-verify\`
- **Eval Output Dirs (anchored to NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY):**
  - NorthStar v0.3 (`261p`): `D:\tmp\northstar-eval-runs-v0.3\exp_a08_2k\`
  - `suite31_hw` (`90p`): `D:\tmp\uni-omr-suite31-ood\exp_a08_2k\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a08-bd3-measure-repair-header-verify.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_a08_bd3_measure_repair/`
  - Eval JSONs: `evals/exp_a08_2k_northstar_v03.json`, `evals/exp_a08_2k_suite31_hw.json`

---

## 4. Required Training & Eval Data (License & Leak Compliance)

- **Baseline Checkpoint (`--init-from`, frozen backbone):**
  - `D:\tmp\iter23-milestones\step_002000_ema.pt` (HF: `checkpoints/iter23_s2/milestones/step_002000_ema.pt`)
  - **Verified Baseline Metrics on Disk (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY):**
    - **NorthStar v0.3 (`261p`, `D:\tmp\northstar-eval-runs-v0.3\iter23_s2_2k\report.json`):** `NS = 52.47`, `NS_nc = 51.37`, `TierW = 54.26`, `CDR = 73.83 (21.05% CFR)`, `ALS = 89.22 (2.33% CFR)`, `RWP = 73.47 (20.25% CFR)`, **`HWM = 40.38`**, **`CFR_HWM = 25.00%`**, `NC = 22/24` (`NMHR = 8.33%`).
    - **`suite31_hw` (`90p`, `D:\tmp\uni-omr-suite31-ood\iter23_s2_2k\report.json`):** `PR = 0.9529 / 0.9330`, `HW14 = 0.4248 / 0.3715`, `All45 = 0.7886 / 0.7583` (`100%` printed clean DecOK). *(Compute exact `HW11_valid` apples-to-apples from the same baseline JSON during A/B comparison.)*
- **Training Manifest:** Active unified `bekern-full` commercial-clean manifest (`D:\tmp\uni_fullpage_iter23.jsonl` / HF `datasets/iter23/`, `0` OOV, `0` eval overlap, `v7_hw85_full` stratification).
- **License & Quarantine Compliance:** 100% permissive (`PDM 1.0`, `CC0`, `CC-BY`, `MIT/BSD/Apache`). **ZERO** `CC-BY-NC` (`cvc-muscima`), **ZERO** BnF Gallica (`debussy-omr`), **ZERO** `openewld` non-PD, **ZERO** `suite31`/`NorthStar v0.3` overlap.
- **Eval Packs (STRICTLY v0.3 + `suite31_hw`):**
  - `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261p`, `24` negative controls)
  - `data-gen/score-corpus/suite31/suite31_hw_manifest.json` (`90p` = 45 pieces × clean/photo)

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# Pre-launch CPU unit tests (zero-init parity, sliding-window mask, span-edit head, contrastive header corruption)
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_bd3_measure_repair.py -v

# Frozen-backbone 2k-step A100 proxy (~25 min; short-proxy EMA 0.99/1 to avoid EMA-lag trap)
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23-milestones\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --freeze-encoder --freeze-decoder `
  --bd3-measure-repair --bd3-n-layers 3 --bd3-window-radius 64 --bd3-span-edit-head `
  --bd3-cascade-views 2 `
  --use-header-verify-head --header-verify-layers 2 --header-contrastive-prob 0.25 `
  --header-verify-loss-weight 0.50 --bd3-edit-loss-weight 0.35 `
  --steps 2000 --lr 3e-4 --warmup-steps 100 --weight-decay 0.01 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --bf16 --no-cudnn --save-every-minutes 5.0 `
  --eval-every 1000 --hf-sync-repo gregoreesmaa/sheet-music-converter-omr `
  --hf-sync-prefix checkpoints/exp_a08_bd3_measure_repair `
  --out-dir D:\tmp\mvd-runs\exp-a08-bd3-measure-repair-header-verify
```

**Post-Run Dual Evaluation Commands (compare BOTH RAW and EMA checkpoints):**

```powershell
# 1. suite31_hw (90p) with verifier-gated BD3-MeasureRepair + HeaderVerifyHead
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\mvd-runs\exp-a08-bd3-measure-repair-header-verify\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --bf16 --no-cudnn `
  --use-bd3-measure-repair --bd3-repair-passes 2 --header-verify-thresh 0.80 `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_a08_2k

# 2. NorthStar v0.3 (261p) with verifier-gated BD3-MeasureRepair + HeaderVerifyHead
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\mvd-runs\exp-a08-bd3-measure-repair-header-verify\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --bf16 --no-cudnn `
  --use-bd3-measure-repair --bd3-repair-passes 2 --header-verify-thresh 0.80 `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_a08_2k
```

---

## 6. 5-Minute Checkpointing & Remote HF Resume Plan

- **Atomic Checkpointing:** `--save-every-minutes 5.0` writes `latest.pt.tmp` + `latest_ema.pt.tmp` → `fsync` → `os.replace`, plus milestone saves at `step_001000` and `step_002000`.
- **Ephemeral-VM HF Sync & Auto-Resume (Colab):** On startup, the launcher checks HF `checkpoints/exp_a08_bd3_measure_repair/` and resumes automatically from the latest rolling checkpoint; incremental checkpoints push to HF every `10 min` and on `SIGTERM`/exit.
- **Resume Command (if preempted):** Re-run the exact launch command above with `--resume` appended (same `--out-dir` and `--hf-sync-prefix`).
- **3–5 Min Early Health Check:** Verify only `4.53M` trainable params (encoder & decoder frozen), finite `bd3_ce` / `bd3_edit` / `header_verify` losses, BF16 active, `GPU util >= 85%`, and zero OOM.

---

## 7. Evaluation Gate & Decision Tree (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

All comparisons are apples-to-apples against `iter23_s2_2k` (`step_002000_ema.pt`, single-pass AR without repair) on **NorthStar v0.3 (`261p`)** and **`suite31_hw` (`90p`)**, verifying `rust_pages == n_pages` and checking both RAW and EMA checkpoints:

| Metric | Baseline (`iter23_s2_2k`) | Go-Gate Target (`EXP-A08`) |
|---|---|---|
| `suite31_hw` `HW11_valid` (clean &/or photo) | baseline `iter23_s2_2k` | **`>= +2.5 pp`** |
| NorthStar v0.3 (`261p`) `HWM` | `40.38` | **`>= +3.0` (`>= 43.38`)** |
| NorthStar v0.3 (`261p`) `CFR_HWM` | `25.00%` | **`>= 5.0 pp` drop (`<= 20.00%`)** |
| End-to-End Inference Latency Overhead | `1.00×` | **`< +8%` (`<= 1.08×`)** |
| Printed (`PR` / `CDR` / `RWP`) & `NC` Gate | `PR 0.9529/0.9330`, `22/24` NC | **`0` printed regression, `0` new NC FPs** |

- **PROMOTE:** Meets **all** Go-Gate thresholds (`HW11_valid >= +2.5 pp`, NorthStar v0.3 `HWM >= +3.0`, `CFR_HWM` drop `>= 5.0 pp`, latency `< +8%`, zero printed/NC regression) → merge `BD3-MeasureRepair` + `HeaderVerifyHead` into `uni_omr_v2.py` default inference, enable joint fine-tuning in `iter24`, and activate `learn-from-northstar` / `learn-from-suite31`.
- **ITERATE:** `HeaderVerifyHead` achieves `>= 90%` header-error detection accuracy OR `BD3-MeasureRepair` fixes `>= 30%` of `RBE != 0` bars, but net `HW11_valid` gain is `+1.0..+2.4 pp` or `HWM` gain is `+1.5..+2.9` → diagnose whether bottleneck is (a) frozen-backbone feature mismatch (unfreeze top 2 decoder layers at `0.1×` LR), (b) `header_verify_thresh` calibration (`0.70` vs `0.80` vs `0.90`), or (c) `sample_measure_cascade_views` distribution mismatch (harvest real AR error drafts from `iter23_s2_2k` on training pages for on-policy repair training), and immediately queue `EXP-A08b`.
- **DISCARD:** `HW11_valid < +1.0 pp` AND `HWM < +1.0` AND `CFR_HWM` drop `< 2%` (or latency overhead `> +15%` with no verifier gain) → keep existing `2.43M` `BD3ReMDMRepairHead` unchanged and drop the `+2.10M` upgrade cleanly.
