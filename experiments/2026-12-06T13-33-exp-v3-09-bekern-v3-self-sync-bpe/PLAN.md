# PLAN — `2026-12-06T13-33-exp-v3-09-bekern-v3-self-sync-bpe` (`EXP-V3-09`)

**Status:** `PLANNED (QUEUED)`  
**DAG:** `depends_on: []` (pre-GPU prerequisite: `bekern-v3` encoder/decoder PR in `mscz-rs` + `bekern_full.py` + `iter26` manifest re-encoding)  
**Baseline Commit SHAs:** `sheet-music-converter@5607901` | `mscz-rs@82643c0`  
**Pre-Reset Freeze Guard:** Per `docs/BEKERN_V3_RFC.md`, `bekern-v3` MUST be implemented in a strictly dual-schema / backward-compatible manner — **NEVER** mutate `bekern-full` (`v2`) token IDs `0..746` or break `<schema:v1>` / `<schema:v2a>` / `<schema:full>` decoding for existing `iter19..26+` checkpoints.

---

## 1. Platform Chosen & Rationale

- **CPU Prerequisite Prep (Local Ryzen 7 7800X3D):** Implement `bekern-v3` encoder/decoder in `mscz-rs` and Python tokenizer/FSA in `tmp-train/mvd/bekern_full.py` (or `bekern_v3.py`), run 100% round-trip parity tests, train/freeze the multilingual Layer-3 BPE table (`1024..4095`), and re-encode the `43,722`-row `iter26` manifest on CPU (`~15–30 min` local).
- **GPU Training Proxy:** **Google Colab A100 (40/80 GB, BF16 native)** — zero L4 fallback.
  - **Why Colab A100:** Two matched from-scratch 4,000-step runs (Treatment `bekern-v3` + Control `bekern-full`) on full-page multi-scale `iter26` data require BF16 throughput and `>= 40 GB` VRAM to avoid Windows WDDM/cuDNN bottlenecks and complete cleanly inside a single Colab session window.
  - **Estimated Wall-Clock & Budget:** ~1.8–2.5 hrs per 4,000-step arm on A100 (~3.6–5.0 hrs total for both arms, ~45–65 Colab compute units total).
- **Evaluation:** Local RTX 4080 SUPER (or Colab A100) running `eval_northstar_runner.py` (v0.3) and `eval_uni_suite31.py` (`suite31_hw`), both decoding via `mscz-rs` (`assembly-serialize bekern2musicxml`).

---

## 2. Identifiers for Follow-Up Queries

*(Populate live Colab session IDs / launcher script paths immediately upon launch and commit/push.)*

- **Launcher Scripts (to be added at launch):**
  - `experiments/2026-12-06T13-33-exp-v3-09-bekern-v3-self-sync-bpe/colab_remote_exp_v3_09.py`
  - `experiments/2026-12-06T13-33-exp-v3-09-bekern-v3-self-sync-bpe/launch_exp_v3_09.ps1`
- **Colab Runtime:** `PENDING (QUEUED — Slot 1 or Slot 2 A100)`
  - Query status: `.\.venv\Scripts\colab.exe list` / inspect `D:\tmp\exp-v3-09\launch.log`
- **Local Staging & Eval Dirs:**
  - `D:\tmp\exp-v3-09\` (re-encoded manifests, parity logs, local milestone pulls)
  - `D:\tmp\northstar-eval-runs-v0.3\exp_v3_09_bekern_v3\` & `D:\tmp\northstar-eval-runs-v0.3\exp_v3_09_control_v2\`
  - `D:\tmp\uni-omr-suite31-ood\exp_v3_09_bekern_v3\` & `D:\tmp\uni-omr-suite31-ood\exp_v3_09_control_v2\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-33-exp-v3-09-bekern-v3-self-sync-bpe.json`
  - Treatment checkpoints (`bekern-v3`): `checkpoints/exp_v3_09_bekern_v3_self_sync_bpe/`
  - Control checkpoints (`bekern-full` 4k): `checkpoints/exp_v3_09_control_bekern_full/`
  - Re-encoded manifest: `datasets/iter26_delta_shards/uni_fullpage_iter26_bekern_v3_colab.jsonl`
  - Eval JSONs: `evals/exp_v3_09_northstar_v03.json`, `evals/exp_v3_09_suite31_hw.json`

---

## 3. Prerequisite Engineering Checklist (Before GPU Launch)

1. **`mscz-rs` Dual-Schema `<schema:v3>` PR (`C:\Users\grego\projects\mscz-rs`):**
   - Add `<schema:v3>` encoder & decoder alongside existing `<schema:v1>`, `<schema:v2a>`, `<schema:full>` (100% backward compatible).
   - Emit explicit `<staff-1>`..`<staff-16>` tags (O(1) staff routing in `decode.rs`; no positional `<staff>` shift cascades).
   - Emit measure-local inline Layer-3 spans (`<lyr>`, `<tempo>`, `<dir>`, `<harm>`, `<reh>`, `<fb>` ... `</text_span>`) anchored to the immediate preceding note/chord or measure beat 0 (removing system-end `@i` note-index anchors).
   - Add explicit `pedal-open`/`pedal-close` and `volta-3+` tokens; preserve exact Unicode/diacritics (zero diacritic stripping).
   - **Parity Gate:** `cargo test` in `mscz-rs` passes 100%, including round-trip parity (`Note F1 == 1.0`, `S_struct == 1.0`, `S_expr == 1.0`) on the full `mscz-rs` parity suite + `ds0001`/`ds0037`/`ds0409` + multi-voice vocal/lieder lyric cases.
2. **Python `bekern-v3` Tokenizer, BPE Codec & Grammar FSA (`tmp-train/mvd/`):**
   - Partition token space cleanly: `0..1023` structural + musical grammar tokens (`<pad>`, `<bos>`, `<eos>`, `<sys>`, `<empty>`, `<schema:v3>`, `<staff-1..16>`, `pedal-open`/`pedal-close`, `volta-3+`, pitches/durations/clefs/keys/meters/expressives) + `1024..4095` multilingual BPE Layer-3 subword vocab with UTF-8 byte fallback (or UTF-8-automaton-masked Layer-3 text), guaranteeing `0%` OOV and zero diacritic loss.
   - Update `BekernV3GrammarState` FSA to validate `<staff-k>` bounds and inline Layer-3 text spans without disrupting rhythmic bar-duration tracking.
   - Add unit tests verifying round-trip encode/decode, Layer-3 CE masking, and mean token-length compression (`>= 15%` shorter on vocal/lieder pages) on CPU.
3. **Corpus Re-Encoding & Variance Audit:**
   - Re-encode `D:\tmp\uni_fullpage_iter26.jsonl` (`43,722` rows) to `D:\tmp\uni_fullpage_iter26_bekern_v3.jsonl` using identical images and splits (zero image/sample drift between Treatment and Control).
   - Run `audit_hw_variance.py --strict` (0 OOV, 0 Vault-60 leakage, 100% permissive license check).
   - Measure and record exact token-length statistics (mean, p50, p95, truncation rate at `max_len`) for `bekern-v3` vs `bekern-full` before launching GPU training.
   - Upload `uni_fullpage_iter26_bekern_v3_colab.jsonl` to HF `datasets/iter26_delta_shards/`.

---

## 4. Required Training & Eval Data

- **Identical Image Corpus for Both Arms (`iter26` — `43,722` Rows, `VARIANCE.md v4` Strict `EXIT 0`):**
  - HF Hydration (zero re-pack of image tars):
    - `datasets/iter25_shards/shards/*.tar` (`13` shards, `25,453` rows) -> `/content/data/iter25/`
    - `datasets/iter26_delta_shards/shards/*.tar` (`10` shards, `5.00 GB`, `18,269` rows) -> `/content/data/iter26_delta/`
  - **Control Manifest (`bekern-full` `v2`):** `datasets/iter26_delta_shards/uni_fullpage_iter26_colab.jsonl` (`43,722` rows)
  - **Treatment Manifest (`bekern-v3`):** `datasets/iter26_delta_shards/uni_fullpage_iter26_bekern_v3_colab.jsonl` (`43,722` rows, identical image paths & row order)
  - **Domain Breakdown:** `printed` `23,164` | `hw_sim` `18,637` | `real_hw_gold` `195` | `real_hw_pseudo` `549` | `pre_engraved` `71` | `neg_control` `1,106` (`2.53%`).
  - **License Confirmation:** 100% commercial-permissive allowlist (`VARIANCE.md v4` `EXIT 0`); **ZERO** `CC-BY-NC` (`cvc-muscima`), **ZERO** BnF Gallica (`debussy-omr`), **ZERO** `openewld` copyright leaks, **ZERO** Vault-60 leakage.
- **Initialization:** **From scratch** (random decoder & encoder initialization — NO `--init-from` warm-start from `iter25/26`), identical seed (`--seed 42`) across both arms so the representation is the **only** variable changed.
- **Eval Datasets:**
  - **OMR-NorthStar v0.3 (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1)** — primary gate (`NS`, `S_expr_text`, `lyr F1`, `CFR_T5`, `M_geom`, `CDR`, `RWP`, `ALS`, `HWM`, `24/24 NC`).
  - **`suite31_hw` (`90p`, `suite31_hw_manifest.json`)** — secondary OOD printed + real-HW verification (`printed_clean/photo`, `hw_clean/photo`, `DecOK`).

---

## 5. Exact Launch Command, Perf Gate & Hyperparameters

### A. Mandatory Pre-Launch 20-Step Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`)
Before committing to the 4,000-step run, both arms MUST pass the 20-step perf gate on Colab A100 (steady-state steps 6–20):
- `GPU util >= 85%`, `data-wait <= 15%`, zero NaNs, finite loss curve, BF16 active.
- Record measured `steps/s`, `samples/s`, `tokens/s`, and peak VRAM in this `PLAN.md` immediately after the gate passes.

### B. Matched 4,000-Step From-Scratch Proxy Commands (Colab A100, BF16)

**Arm 1 — Treatment (`bekern-v3`):**
```bash
python3 -u tmp-train/mvd/train_uni_v2.py \
  --manifest /content/data/uni_fullpage_iter26_bekern_v3_colab.jsonl \
  --out-dir /content/runs/exp_v3_09_bekern_v3 \
  --grammar-version v3 \
  --seed 42 \
  --max-steps 4000 \
  --stratified-preset v11_iter26 \
  --pure-ce-keep-router \
  --text-aux-loss-weight 0.75 \
  --expr-token-loss-weight 1.5 \
  --bf16 \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --save-every 1000 \
  --save-every-minutes 5.0 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-ckpt-prefix checkpoints/exp_v3_09_bekern_v3_self_sync_bpe
```

**Arm 2 — Control (`bekern-full` `v2`, identical images & hyperparameters):**
```bash
python3 -u tmp-train/mvd/train_uni_v2.py \
  --manifest /content/data/uni_fullpage_iter26_colab.jsonl \
  --out-dir /content/runs/exp_v3_09_control_v2 \
  --grammar-version full \
  --seed 42 \
  --max-steps 4000 \
  --stratified-preset v11_iter26 \
  --pure-ce-keep-router \
  --text-aux-loss-weight 0.75 \
  --expr-token-loss-weight 1.5 \
  --bf16 \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --save-every 1000 \
  --save-every-minutes 5.0 \
  --hf-repo gregoreesmaa/sheet-music-converter-omr \
  --hf-ckpt-prefix checkpoints/exp_v3_09_control_bekern_full
```

*(Note: `--gpu-ema-decay 0.99 --gpu-ema-every 1` avoids the short-proxy EMA lag trap documented in `running-an-experiment/SKILL.md` §4: at 4,000 steps `0.99^4000 ~ 0`. Both `RAW` and `EMA` checkpoints at step `4000` will be evaluated and compared in `OUTCOME.md`.)*

---

## 6. 5-Minute Checkpointing & Remote HF Auto-Resume Plan

- **Atomic Rolling Checkpoints:** `--save-every-minutes 5.0` writes both raw (`latest.pt`) and EMA (`latest_ema.pt`) via atomic `.tmp` -> `os.replace`, plus permanent milestones at steps `1000, 2000, 3000, 4000`.
- **Ephemeral-VM HF Sync & Auto-Resume (MANDATORY on Colab):**
  - On startup, `colab_remote_exp_v3_09.py` checks HF Private Hub (`checkpoints/exp_v3_09_bekern_v3_self_sync_bpe/latest.pt` or `checkpoints/exp_v3_09_control_bekern_full/latest.pt`) and automatically passes `--resume <downloaded_latest.pt>` if present.
  - Every `10–15 min` (and on `SIGTERM` / final flush), the wrapper pushes `latest.pt`, `latest_ema.pt`, milestones, and `train.log` to HF Private Hub so Colab disconnects or VM preemptions lose at most 10–15 minutes of compute.
- **Manual Resume Command (if preempted):** Re-run `launch_exp_v3_09.ps1` (auto-detects HF `latest.pt` and resumes seamlessly) or pass `--resume /content/runs/<arm>/latest.pt`.
- **Mandatory 3–5 Minute Early Health Check-In:** Verify BF16 active, zero OOM/NaN, finite decreasing CE loss, and first 5-minute checkpoint written cleanly.

---

## 7. Evaluation Gate & Hard Decision Tree

### Evaluation Protocol (Apples-to-Apples via `mscz-rs`)
Both Treatment (`bekern-v3`, step 4000 RAW + EMA) and Control (`bekern-full`, step 4000 RAW + EMA) decode through `mscz-rs` (`assembly-serialize bekern2musicxml --out <dir> --stem <stem>`, asserting **`rust_pages == n_pages`** with zero silent Python fallback) into MusicXML, then score identically on:
1. **OMR-NorthStar v0.3 (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1):**
   - Primary decision metrics: `NS` (composite), `S_expr_text`, `lyr F1`, `CFR_T5` (Tier-5 multi-staff crash/failure rate), mean token length vs control, and `24/24 NC` pass count (missing pred files = `INCONCLUSIVE`, never `PASS`).
2. **`suite31_hw` (`90p`, `suite31_hw_manifest.json`):**
   - `printed_clean`, `printed_photo`, `hw_clean`, `hw_photo`, `all45_clean/photo`, and `DecOK`.

### Hard Decision Tree ("What We Do With the Result")

| Verdict | Exact Quantitative Condition (Treatment `bekern-v3` vs Matched 4k `bekern-full` Control) | Immediate Action |
|---|---|---|
| **`PROMOTE`** | `S_expr_text >= control + 0.15` (`~0.32 -> >= 0.47` and `lyr F1 >= 0.25`) **AND** `CFR_T5` drops `>= 5 pp` **AND** `NS >= control + 2.5` **AND** mean token length reduced `>= 15%` | Lock `bekern-v3` (`<schema:v3>`) as the **canonical grammar for from-scratch `UniOMRv3`**; wire into all downstream `UniOMRv3` pretraining/SFT/RLVR pipelines. |
| **`ITERATE`** | `S_expr_text` jumps `>= +0.15` over control, **but** `mscz-rs` `v3` decoder hits edge-case failures (e.g., multi-voice lyrics, pickup/tuplet inline attachment, or `DecOK` regressions) holding back `CFR_T5` or `NS` | Run forensic scout (`learn-from-northstar` + `learn-from-suite31`), harden `mscz-rs` `v3` decoder edge cases + unit tests, and immediately queue a follow-up `depends_on: ["2026-12-06T13-33-exp-v3-09-bekern-v3-self-sync-bpe"]` re-eval / re-train experiment. |
| **`DISCARD`** | `S_expr_text < control + 0.05` **AND** `NS < control + 0.5` | Cleanly discard `bekern-v3` for `UniOMRv3`, keep `bekern-full` (`v2`) as canonical, document root causes in `OUTCOME.md`, and reallocate A100 budget to higher-ROI `UniOMRv3` arms. |
