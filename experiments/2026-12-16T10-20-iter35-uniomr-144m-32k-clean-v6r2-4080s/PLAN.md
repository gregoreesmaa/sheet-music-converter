# PLAN — `2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s`

## 1. Platform, Identifiers & Pre-Launch Perf Gate
- **Platform:** Local **RTX 4080 SUPER (`16 GB` WDDM, BF16, NCHW, `--no-cudnn`, CUTLASS SDPA, `--grad-checkpoint`, `B=1, ga=8`, `$0.00 / 0.00` Dec Colab CU)** — Dec 2026 Colab budget preserved at `301.79 CU`.
- **Architecture:** Exact **`v3_rebalanced_140m` (`144.5M`, Option A)** — **100% lossless warm-start** from `iter34_8k_ema`, **`40.5 MB` WebGPU/NPU cross-KV cache**.
- **Follow-Up Query Identifiers:**
  - Local output dir: `D:\tmp\uniomr-144m-iter35`
  - Live training log: `D:\tmp\uniomr-144m-iter35\train_log.jsonl`
  - Stream telemetry: `D:\tmp\uniomr-144m-iter35\stream_variance_telemetry.jsonl`
  - Background `taskId`: *(recorded on launch)*
  - HF Private Hub (`gregoreesmaa/sheet-music-converter-omr`): `runs/2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s.json`, `checkpoints/2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s/`, `evals/2026-12-16T10-20-iter35-uniomr-144m-32k-clean-v6r2-4080s_northstar_v03.json`
- **Mandatory Pre-Launch 20-Step Perf Gate (`optimize-training-perf`):**
  - Run 20-step perf + parity gate before committing to `32,000` steps: require `GPU util >= 85%`, `data_wait <= 15%`, Windows 4080S `peak_vram <= 13.8 GB`, `nonfinite_skips == 0`, and verified LilyPond `40s` JIT queue flow.
  - Expected budget (from identical `v3_rebalanced_140m` `iter34` gate): `~2.67s/step` (`~3.0h` per `4k` milestone, `~23.7h` for `32k` + `~0.6h` post-SFT RLVR), `~5.5–6.0 GiB` peak VRAM.

---

## 2. Required Training & Eval Data (All 6 Permanent Root-Cause Cures Active From Step 0)
- **Training Manifest:** `D:\tmp\uni_fullpage_v3_140m_v6_r2_jit.jsonl` (`68,608` rows, **`0` poisoned multirest rows**, `cb94c6e`, `VARIANCE.md v6.4` commercial-clean permissive allowlist, `0` `CC-BY-NC`, `0` eval leakage).
- **Symbolic JIT Catalog:** `D:\tmp\symbolic_score_catalog_iter33.jsonl` (`88,847+` commercial-clean works).
- **Warm-Start Checkpoint (`--init-from`):** `D:\tmp\uniomr-144m-iter34\uni_omr_v2_ema_step008000.pt` (`iter34_8k_ema`, `NS = 59.74`, `M_geom = 72.56`, `24/24` NC PASS).
- **Closed-Loop Deficit JSON (`G10`):** `D:\tmp\iter34_8k_northstar_deficits.json` (fixed `*_pct` scaling + `s_expr_text*` routing).
- **Eval Benchmark:** `OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1).
- **6 Permanent Root-Cause Upgrades Active From Step 0:**
  1. Clean `v6_r2` multirest GT (`cb94c6e`, `68,608` rows, `0` poisoned multirest rows).
  2. `--online-jit-render-timeout-sec 40.0` (`09719ca`, LilyPond `8.4s -> 40s`, unlocking full `36.6%` LilyPond share).
  3. `--eos-token-loss-weight 5.0` + `_cap_token_ids` `EOS_ID` preservation & truncation telemetry (`c83704c`).
  4. Upgraded `rlvr_verifier.py`: `tail_bar_loop_penalty` (unpitched percussion + Dice `>= 0.90`), `multirest_double_emit_penalty`, `sys_count_alignment_penalty`, and `span_balance_penalty` (`1705d2b` + today's commit).
  5. `G10` stream-telemetry fixes (`9e80468`: `sid` precedence, micro-epoch reset, `p_on=0.45 / p_real=0.40 -> p_eff≈0.624`).
  6. Fixed `D:\tmp\iter34_8k_northstar_deficits.json` (`*_pct` scaling + `s_expr_text*` routing).

---

## 3. Hyperparameter / Differentiable / HPO Discipline Gate (MANDATORY)
Every modified or introduced hyperparameter in `iter35` has been checked against the Differentiable-First or HPO rule:
- **Discrete / Structural Knobs (non-differentiable by nature):**
  - `--eos-token-loss-weight 5.0` (class-imbalance CE multiplier on single-token `<eos>` — discrete loss weight; monitored via `eos` truncation/loop telemetry and milestone NorthStar evals).
  - `--online-jit-render-timeout-sec 40.0` (subprocess wall-clock timeout for LilyPond/MuseScore/Verovio — external OS timeout, not differentiable).
  - `p_on = 0.45` / `p_real = 0.40` (`p_eff ≈ 0.624` target matching `VARIANCE.md v5/v6.4` `65/35` parity — discrete data-mix rate, audited live via `G10` `stream_variance_telemetry.jsonl`).
  - Post-SFT RLVR `T = 0.85` floor & 4 discrete verifier penalties (`tail_bar_loop_penalty`, `multirest_double_emit_penalty`, `sys_count_alignment_penalty`, `span_balance_penalty` — non-differentiable structural reward terms optimized via GRPO).
- **Active HPO Loops Wired Into `iter35`:**
  1. **In-training Online HPO:** `--online-hpo-every 1000 --online-hpo-eta 0.35 --online-hpo-arms buckets,kd_alpha,aug_prob,tok_dropout,lr_mult` (active every `1,000` steps across the `32k` run).
  2. **Outer-Loop `G10` `DeficitJitController`:** Closed-loop JIT engine & category re-weighting driven by fixed `D:\tmp\iter34_8k_northstar_deficits.json` (`*_pct` scaling + `s_expr_text*` routing).
  3. **Post-Checkpoint Decode/Router HPO:** Evaluated at every `4k` milestone (`4k..32k`) on `OMR-NorthStar v0.3` alongside `SUNSET-ON-ITER35` Band-Aid ablation.

---

## 4. Exact Launch Command & 5-Minute Checkpointing / Resume Plan

### Launch Command
```powershell
$env:TMP="D:\tmp"; $env:TEMP="D:\tmp"
.\.venv\Scripts\python.exe -u tmp-train/mvd/train_uni_v2.py `
  --preset v3_rebalanced_140m --bekern-full --bekern-full-stage 2 --require-bekern-full-gt `
  --adaptive-ink-target --max-mem-tokens 4096 --curriculum fullpage --fullpage-frac 1 `
  --max-systems-per-page 16 --stratified-fullpage --stratified-preset v13_iter29 `
  --max-image-repeats 4 --val-count 16 --val-real-hw-count 16 --fullpage-max-dim 1280 `
  --multi-scale --fixed-hw-buckets --max-seq-len 4096 --optimizer muon `
  --muon-lr 0.0002 --lr 0.0001 --weight-decay 0.01 --no-decay-1d --grad-clip 1 `
  --lr-schedule wsd --warmup-steps 1000 --wsd-decay-frac 0.2 --min-lr-ratio 0.05 `
  --steps 32000 --pos2d-lr-scale 0.25 --schema-mask-v1 --use-sys-y-aux `
  --sys-y-loss-weight 0.25 --use-sys-count-aux --sys-count-loss-weight 0.25 `
  --no-use-staff-seg-aux --staff-seg-loss-weight 0 --struct-token-loss-weight 3 `
  --state-token-loss-weight 2.5 --expr-token-loss-weight 1.5 --eos-token-loss-weight 5.0 `
  --logit-z-loss-weight 0.0001 --label-smoothing 0 --mtp-loss-weight 0.05 `
  --text-aux-loss-weight 0.1 --saliency-loss-weight 0.1 --stroke-hog-weight 0 `
  --bd3-repair-weight 0 --mixstyle-prob 0 --tok-dropout 0.12 --cass-prob 0 `
  --augment --aug-prob 0.75 --aug-curriculum-ramp --gpu-ema-decay 0.9985 --gpu-ema-every 5 `
  --save-every-minutes 5 --save-ema-milestones 0 --keep-ema-milestones 10 `
  --ema-milestone-steps 4000,8000,12000,16000,20000,24000,28000,32000 `
  --best-min-step 2000 --eval-every 2000 --eval-ema-only --eval-max-len 1024 `
  --log-every 10 --seed 42 --bf16 --grad-checkpoint --teacher-drop-step 6000 `
  --auto-post-sft-rlvr --post-sft-rlvr-steps 400 --post-sft-rlvr-lr 1e-05 `
  --online-rust-degrade --online-rust-degrade-prob 0.45 --online-rust-degrade-profile-mix variance_v5 `
  --dedup-offline-photos --online-jit-render --online-jit-render-workers 4 `
  --online-jit-render-prob 0.20 --online-jit-render-timeout-sec 40.0 `
  --online-jit-render-catalog D:\tmp\symbolic_score_catalog_iter33.jsonl `
  --online-jit-v64-perturb --online-jit-sym-perturb-prob 0.18 --online-jit-cutmix-prob 0.12 `
  --online-jit-deficit-json D:\tmp\iter34_8k_northstar_deficits.json `
  --enable-g6-visual-aug --enable-g9-loader-parity `
  --g11-batch-fda-prob 0.10 --g11-local-band-mixstyle-prob 0.25 --g11-style-norm-drop-prob 0.10 `
  --g11-online-polarity-prob 0.015 --g11-enc-patch-drop-prob 0.05 --g11-style-adv-weight 0.02 `
  --g11-dual-view-prob 0.08 --g11-visual-group-dro `
  --online-hpo-every 1000 --online-hpo-eta 0.35 --stream-telemetry-interval 500 `
  --fullpage-manifest D:\tmp\uni_fullpage_v3_140m_v6_r2_jit.jsonl `
  --batch-size 1 --grad-accum 8 --num-workers 0 --prefetch-threads 4 --no-cudnn `
  --out-dir D:\tmp\uniomr-144m-iter35 `
  --init-from D:\tmp\uniomr-144m-iter34\uni_omr_v2_ema_step008000.pt
```

### 5-Minute Checkpointing, Health Check-In & Resume
- **Atomic 5-Min Checkpointing:** `--save-every-minutes 5` saves atomic `.tmp -> os.replace` rolling checkpoints (`uni_omr_v2_latest.pt`, `uni_omr_v2_ema_latest.pt`) plus permanent EMA milestones at `4k, 8k, 12k, 16k, 20k, 24k, 28k, 32k`.
- **Mandatory 3–5 Min Health Check-In:** Verify finite BF16 loss, `VRAM <= 13.8 GB`, `nonfinite_skips == 0`, `timeout_count_by_renderer` showing healthy LilyPond throughput, and `p_eff ≈ 0.624` in `stream_variance_telemetry.jsonl`.
- **Exact Resume Command (if interrupted):** Replace `--init-from ...` with `--resume D:\tmp\uniomr-144m-iter35\uni_omr_v2_latest.pt` (keeping all other flags identical).

---

## 5. Evaluation Gate & Decision Tree ("What We Do With the Result")
Every `4,000` steps (`4k, 8k, 12k, 16k, 20k, 24k, 28k, 32k` + post-SFT RLVR), evaluate on **`OMR-NorthStar v0.3` (`261p`, `24/24` NC, `--no-strict-validate`)** and run the 6-scout `learn-from-northstar` forensic loop:

- **Target Gates:**
  - **`8k` Milestone Target:** **`NS >= 63.0`** (beats overall `198M` ATH `62.46`!), `24/24` NC PASS.
  - **`16k` Milestone Target:** **`NS >= 66.0`**, **`HWM >= 53+`**, **`CFR_max <= 15%`**, **`delta_engraver <= +18`**, **`24/24` NC PASS**.
- **`PROMOTE` (`NS > 62.46`, `24/24` NC PASS):**
  1. Verify clean multirest & loop cure on NorthStar and **immediately delete all 12 `SUNSET-ON-ITER35` Band-Aids** (re-verifying zero regression).
  2. Run `iter35` `ProseLayoutHead` refresh (`Recall@0.5 >= 0.96`), `--raw-decode` `Δ_heur`, `eval_vault60_blind.py`, and Safari-safe W4A16 WebGPU (`<= 90 MB`) + static NPU INT8 (`<= 155 MB`) ONNX export & WebUI promotion.
- **`ITERATE` (Early Pivot to `iter36`):** If 6-scout learning at any `4k` milestone uncovers a higher-leverage upstream data/loss/arch fix that makes continuing `iter35` suboptimal, stop cleanly at the milestone and warm-start `iter36`.
- **`DISCARD`:** If `8k` regresses below `iter34_8k_ema` (`NS < 59.74`) or fails `24/24` NC (`NMHR > 0%`), halt and diagnose root cause before spending further GPU hours.

---

## 6. Anti-Whack-a-Mole & Band-Aid Sunset Gate (MANDATORY)

### A. Active `[WHACK-A-MOLE ESCALATION]` Items & 4-Layer Root-Cause Resolution
| Escalated Failure Mode | 4-Layer Root-Cause Diagnosis | Upstream Fix Baked Into `iter35` From Step 0 |
| :--- | :--- | :--- |
| **Multirest trailing-rest spam (`single-multirest`)** | Layer 1 GT contamination: `77%` of `v6_r1` multirest GT rows had uncollapsed trailing rests | Clean `D:\tmp\uni_fullpage_v3_140m_v6_r2_jit.jsonl` (`0` poisoned rows, `cb94c6e`) + `multirest_double_emit_penalty` (`1705d2b`) |
| **Tail-bar repetition loops & missing `<eos>`** | Layer 2 loss/truncation/RLVR: unweighted `<eos>`, `_cap_token_ids` stripping `EOS_ID`, RLVR loop blind spots | `--eos-token-loss-weight 5.0` + `_cap_token_ids` `EOS_ID` preservation (`c83704c`) + `tail_bar_loop_penalty` (unpitched percussion + Dice `>= 0.90`) + `sys_count_alignment_penalty` + `span_balance_penalty` |
| **Engraver gap (`delta_engraver = +27.91`)** | Layer 1 JIT starvation: LilyPond throttled to `3%` under old `8.4s` timeout | `--online-jit-render-timeout-sec 40.0` (`09719ca`, unlocking full `36.6%` LilyPond share) |
| **Photo drift (`p_eff = 0.6883`) & `s_expr_text` under-routing** | Layer 1/4 telemetry & deficit router bugs | `G10` stream-telemetry fixes (`9e80468`, `p_eff ≈ 0.624`) + fixed `D:\tmp\iter34_8k_northstar_deficits.json` (`*_pct` scaling + `s_expr_text*` routing) |

### B. Band-Aid Sunset Ledger Audit
- **Already Deleted (`UNDO-NOW`, verified net positive on `iter34_8k_ema`):** 4 Python guards (`b2b695f`: `single-multirest` Q `69.6 -> 73.6`, `rest_bar_hyp_unreferenced` `1729 -> 1638`) + Web `shouldBreakInSysMeasureLoop` / `measuresNearEqual` / `maxInSysMeasureRepeat` (`63cc1ba`).
- **Scheduled for Deletion (`SUNSET-ON-ITER35`, 12 bridges):** Delete ALL 12 tagged bridges immediately once `iter35` `4k/8k` verifies clean multirest & loop cure on `OMR-NorthStar v0.3`:
  - **Python (6):** `should_break_consec_rest_bar_loop`, `truncate_duplicate_trailing_systems`, `filter_all_rest_systems`, `should_suppress_early_eos` (`decode_flags.py`), `eval_uni_northstar_infer.py` / `eval_uni_suite31.py` guard calls, `dual_verifier.py` bridge.
  - **Rust `mscz-rs@dfbedb6` (2):** `single_staff_bar_rest_only` and single-staff post-multirest swallower (`src/decode.rs`).
  - **Web `63cc1ba` (4):** `truncateDuplicateTrailingSystems`, `shouldSuppressEarlyEos`, `filterAllRestSystems` (`web/decode_guards.js`), `selectTokenAtWithEosGuard` (`web/v2_runtime.js`).
