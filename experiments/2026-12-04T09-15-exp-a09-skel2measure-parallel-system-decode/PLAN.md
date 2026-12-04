# PLAN — EXP-A09: `Skel2Measure` Skeleton-First Parallel System Decoding (`2026-12-04T09-15-exp-a09-skel2measure-parallel-system-decode`)

- **Experiment ID:** `EXP-A09` (`2026-12-04T09-15-exp-a09-skel2measure-parallel-system-decode`)
- **Tier:** Architecture Track — Structural Skeleton-First & Parallel System Decoding (`+0.02M` params)
- **Status:** `PLANNED (READY — 2k-Step A100 Proxy)`
- **Baseline Commit:** `e61eeb3`
- **Dependencies:** `iter23_s2` `step_002000_ema.pt` (`vocab_size=747`, `bekern-full`, 12L `YOCO-CLA` decoder with `yoco_cross_banks=(0, 3, 7)` in `tmp-train/mvd/uni_omr_v2.py`)

---

## 1. Hypothesis & Mechanism

Full-page autoregressive OMR decodes `1,200–3,500` tokens strictly sequentially across `4–10` systems. This causes two coupled failures on dense printed and handwritten scores:
1. **Sequential Error Propagation & Drift:** A single missed system break, dropped staff (`4→3`), or drifting measure count in system 1–2 derails every subsequent system (`layout_segmentation_pct = 5.12%`, `global_context_drift_pct = 7.45%` on NorthStar v0.3 `iter23_s2_2k`).
2. **Sequential Latency Bottleneck:** Decoding systems one after another under-utilizes GPU parallelism even though systems on a page are conditionally independent once their global structural frame (system boundaries, staff clefs/keys/meters, and barline count) is anchored.

**EXP-A09 (`Skel2Measure`)** unlocks **Skeleton-First Parallel System Decoding** with virtually zero new parameters (**`+0.02M` params** — just 2 new mode embeddings + lm_head rows):

1. **2 Mode Control Tokens (`+0.02M` params):**
   - Add `<mode:skel>` and `<mode:fill>` to the existing `YOCO-CLA` 12L decoder (`d_model=768`: `2 × 768 × 2` weights across `tok_emb` + `lm_head` ≈ `3K`–`20K` params including optional system-index prompt tokens `<sys_idx:0..15>`).
2. **Two-Phase Decoding Sharing Cached `yoco_cross_banks=(0, 3, 7)` KV:**
   - **Phase 1 — Global Structural Skeleton (`<mode:skel>`, `~80–120` tokens):** From visual memory `mem_final`, the decoder first emits a compact page-wide structural skeleton containing only `<sys>`, `*clef*`, `*k[...]`, `*M*/*`, and measure anchors `=bar_1..N` across all systems on the page. Because the skeleton is `~15×` shorter than full `bekern-full`, the model plans global staff count, omitted-clef inheritance, and measure alignment before committing to dense noteheads.
   - **Phase 2 — Batched Parallel System Fill (`<mode:fill>`, batch size `= n_systems`):** Slice the predicted skeleton into `S` per-system conditioning prefixes (`<mode:fill> <sys_idx:s> <skel_s>`) and decode **all `S` systems in parallel across the batch dimension**, reusing the already-computed encoder visual cross-attention KV cache (`yoco_cross_banks=(0, 3, 7)`) broadcast across the `S` system batch entries (zero redundant visual encoder or cross-KV projection work!).
3. **Dual-Mode 50/50 Training Curriculum:**
   - Warm-start from `iter23_s2` `step_002000_ema.pt` and train for `2,000` steps with a **50/50 mix** of:
     - **50% Standard full-page `bekern-full` targets** (preserves full backward compatibility and zero printed regression), and
     - **50% Skeleton-First targets** (Phase-1 `<mode:skel>` global skeleton target + Phase-2 `<mode:fill>` per-system fill targets extracted deterministically from ground-truth `bekern-full` via `bekern_skeleton.py`, with optional 10% mild skeleton-bar-count jitter so Phase-2 fill remains robust to slight Phase-1 bar count errors).

---

## 2. Platform Chosen & Rationale

- **Platform:** **Colab A100 40GB/80GB (BF16 native)** (fallback: **Local RTX 4080 SUPER 16GB**, `--bf16 --no-cudnn`).
- **Rationale:** Full unfrozen 2k-step fine-tuning of the 12L `YOCO-CLA` decoder (plus encoder) with 50/50 standard + skeleton-first targets requires BF16 throughput and 40GB VRAM to pack batched per-system Phase-2 fill targets cleanly without gradient-accumulation bottlenecks.
- **Estimated Wall-Clock & Cost:** `2,000` steps on Colab A100 ≈ **`~45 minutes`** (`~6–8 CU` on A100); `~2.2 hours` on Local RTX 4080 SUPER (`$0`).

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session / Slot:** `TBD on launch` (target: next free Colab A100 slot via `.\.venv\Scripts\colab.exe` or `tmp-train/mvd/run_colab_iter.py`)
- **Local Out Dir (if run locally / pulled artifacts):** `D:\tmp\mvd-runs\exp-a09-skel2measure-parallel-system-decode\`
- **Eval Output Dirs (anchored to NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY):**
  - NorthStar v0.3 (`261p`): `D:\tmp\northstar-eval-runs-v0.3\exp_a09_2k\`
  - `suite31_hw` (`90p`): `D:\tmp\uni-omr-suite31-ood\exp_a09_2k\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T09-15-exp-a09-skel2measure-parallel-system-decode.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_a09_skel2measure/`
  - Eval JSONs: `evals/exp_a09_2k_northstar_v03.json`, `evals/exp_a09_2k_suite31_hw.json`

---

## 4. Required Training & Eval Data (License & Leak Compliance)

- **Baseline Checkpoint (`--init-from`):**
  - `D:\tmp\iter23-milestones\step_002000_ema.pt` (HF: `checkpoints/iter23_s2/milestones/step_002000_ema.pt`)
  - **Verified Baseline Metrics on Disk (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY):**
    - **NorthStar v0.3 (`261p`, `D:\tmp\northstar-eval-runs-v0.3\iter23_s2_2k\report.json`):** `NS = 52.47`, `NS_nc = 51.37`, `TierW = 54.26`, `CDR = 73.83 (21.05% CFR)`, `ALS = 89.22 (2.33% CFR)`, `RWP = 73.47 (20.25% CFR)`, **`HWM = 40.38`**, **`CFR_HWM = 25.00%`**, `NC = 22/24` (`NMHR = 8.33%`).
    - **`suite31_hw` (`90p`, `D:\tmp\uni-omr-suite31-ood\iter23_s2_2k\report.json`):** `PR = 0.9529 / 0.9330`, `HW14 = 0.4248 / 0.3715`, `All45 = 0.7886 / 0.7583` (`100%` printed clean DecOK, `printed_clean` mean `135.13 tok/s`). *(Compute exact `HW11_valid` and median page wall-clock seconds apples-to-apples from the same baseline JSON during A/B comparison.)*
- **Training Manifest:** Active unified `bekern-full` commercial-clean manifest (`D:\tmp\uni_fullpage_iter23.jsonl` / HF `datasets/iter23/`, `0` OOV, `0` eval overlap, `v7_hw85_full` stratification). Skeleton targets are derived deterministically on-the-fly from ground-truth `bekern-full` sequences (zero new dataset storage required).
- **License & Quarantine Compliance:** 100% permissive (`PDM 1.0`, `CC0`, `CC-BY`, `MIT/BSD/Apache`). **ZERO** `CC-BY-NC` (`cvc-muscima`), **ZERO** BnF Gallica (`debussy-omr`), **ZERO** `openewld` non-PD, **ZERO** `suite31`/`NorthStar v0.3` overlap.
- **Eval Packs (STRICTLY v0.3 + `suite31_hw`):**
  - `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`261p`, `24` negative controls)
  - `data-gen/score-corpus/suite31/suite31_hw_manifest.json` (`90p` = 45 pieces × clean/photo)

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# Pre-launch CPU unit tests (skeleton extraction round-trip, YOCO cross-bank KV broadcast parity, parallel batch decode)
.\.venv\Scripts\python.exe -m pytest tmp-train/mvd/test_skel2measure.py -v

# 2k-step A100 proxy (50/50 standard + skeleton-first targets, ~45 min; short-proxy EMA 0.99/1)
.\.venv\Scripts\python.exe -u tmp-train/mvd/uni_omr.py `
  --init-from D:\tmp\iter23-milestones\step_002000_ema.pt `
  --manifest D:\tmp\uni_fullpage_iter23.jsonl `
  --skel2measure --skel-prob 0.50 --skel-bar-jitter-prob 0.10 `
  --steps 2000 --lr 1.5e-4 --warmup-steps 100 --weight-decay 0.01 `
  --tok-dropout 0.12 --struct-token-loss-weight 3.0 `
  --gpu-ema-decay 0.99 --gpu-ema-every 1 `
  --bf16 --no-cudnn --save-every-minutes 5.0 `
  --eval-every 1000 --hf-sync-repo gregoreesmaa/sheet-music-converter-omr `
  --hf-sync-prefix checkpoints/exp_a09_skel2measure `
  --out-dir D:\tmp\mvd-runs\exp-a09-skel2measure-parallel-system-decode
```

**Post-Run Dual Evaluation Commands (measure both accuracy AND wall-clock decode speedup; compare RAW & EMA):**

```powershell
# 1. suite31_hw (90p) with Skel2Measure parallel system decoding (shared yoco_cross_banks=(0,3,7) KV)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\mvd-runs\exp-a09-skel2measure-parallel-system-decode\step_002000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --bf16 --no-cudnn `
  --decode-mode skel2measure --skel-max-len 160 `
  --out-dir D:\tmp\uni-omr-suite31-ood\exp_a09_2k

# 2. NorthStar v0.3 (261p) with Skel2Measure parallel system decoding
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_northstar_runner.py `
  --ckpt D:\tmp\mvd-runs\exp-a09-skel2measure-parallel-system-decode\step_002000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --max-dim 1536 --max-len 4096 --use-grammar --use-mtp-spec --bf16 --no-cudnn `
  --decode-mode skel2measure --skel-max-len 160 `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_a09_2k
```

---

## 6. 5-Minute Checkpointing & Remote HF Resume Plan

- **Atomic Checkpointing:** `--save-every-minutes 5.0` writes `latest.pt.tmp` + `latest_ema.pt.tmp` → `fsync` → `os.replace`, plus milestone saves at `step_001000` and `step_002000`.
- **Ephemeral-VM HF Sync & Auto-Resume (Colab):** On startup, the launcher checks HF `checkpoints/exp_a09_skel2measure/` and resumes automatically from the latest rolling checkpoint; incremental checkpoints push to HF every `10 min` and on `SIGTERM`/exit.
- **Resume Command (if preempted):** Re-run the exact launch command above with `--resume` appended (same `--out-dir` and `--hf-sync-prefix`).
- **3–5 Min Early Health Check:** Verify 50/50 standard vs skeleton-first batch ratio, finite `skel_ce` and `fill_ce` losses, BF16 active, `GPU util >= 85%`, and `VRAM < 13.8 GB` (if local 4080S).

---

## 7. Evaluation Gate & Decision Tree (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

All comparisons are apples-to-apples against `iter23_s2_2k` (`step_002000_ema.pt`, standard sequential AR decode) on **NorthStar v0.3 (`261p`)** and **`suite31_hw` (`90p`)**, verifying `rust_pages == n_pages` and checking both RAW and EMA checkpoints (plus standard-mode regression check):

| Metric | Baseline (`iter23_s2_2k`) | Go-Gate Target (`EXP-A09`) |
|---|---|---|
| `suite31_hw` `HW11_valid` (clean &/or photo) | baseline `iter23_s2_2k` | **`>= +1.5 pp`** |
| End-to-End Decode Speedup (same GPU/precision) | `1.00×` | **`>= 1.50×`** |
| Printed (`PR` clean/photo, `CDR`, `RWP`) | `PR 0.9529/0.9330`, `CDR 73.83`, `RWP 73.47` | **`0` printed regression (`Δ >= -0.002`)** |
| NorthStar v0.3 (`261p`) `HWM` / `NC` Gate | `HWM 40.38`, `22/24` NC | **No `HWM` regression (`Δ >= 0`), `0` new NC FPs** |

- **PROMOTE:** Meets **all** Go-Gate thresholds (`HW11_valid >= +1.5 pp`, decode speedup `>= 1.5×`, `0` printed regression, `0` new NC FPs) → promote `Skel2Measure` mode tokens & parallel batched `yoco_cross_banks=(0,3,7)` decode into `iter24` flagship training and WebGPU/ONNX inference roadmap, and run `learn-from-northstar` / `learn-from-suite31`.
- **ITERATE:** Achieves `>= 1.5×` decode speedup with `0` printed regression, but `HW11_valid` gain is `+0.0..+1.4 pp` (e.g. Phase-1 skeleton drops a system on dense HW or Phase-2 fill loses cross-system key/accidental carry-over) → add explicit cross-system running-state conditioning (`<prev_clef/key/meter>` in `<skel_s>`) or pair Phase-1 skeleton with `EXP-A08` `HeaderVerifyHead`, and queue `EXP-A09b`.
- **DISCARD:** Decode speedup `< 1.25×` OR `HW11_valid` regresses (`< -0.5 pp`) OR printed `PR` regresses `> 0.5 pp` even in standard mode → discard `<mode:skel>`/`<mode:fill>` cleanly and keep standard sequential AR + MTP speculative decode.
