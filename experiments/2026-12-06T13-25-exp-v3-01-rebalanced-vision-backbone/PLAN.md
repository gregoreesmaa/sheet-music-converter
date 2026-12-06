# PLAN — `2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone` (`EXP-V3-01`)

- **Status:** `PLANNED (QUEUED)`
- **Baseline Commit SHA:** `5607901` (`origin/master`)
- **DAG:** `depends_on: []` — ready to run on the next free **Google Colab A100** slot after `EXP-L5c` / `EXP-L6b` finish.

---

## 1. Platform Chosen & Rationale

- **Platform:** **Google Colab A100 (40 GB / 80 GB, BF16 native)** via `.\.venv\Scripts\colab.exe` (see `.agents/skills/cloud-colab/SKILL.md`).
- **Rationale:** Both arms are matched **from-scratch 4,000-step** full-page SFT proxies (`batch_size=2`, `grad_accum=4`, effective batch `8`, BF16, FlashAttention-2 on Linux A100). A100 provides native BF16 + FlashAttention-2 with zero Windows cuDNN 9.10 variable-shape stalls and enough VRAM to run without heavy gradient-checkpointing overhead.
- **Estimated Wall-Clock & Compute Budget:**
  - `4,000` steps × 2 arms (Control `pro200m` + Treatment `EXP-V3-01`): `~1.5–2.2 h` per arm (`~3.0–4.4 h` total on A100, `~30–48` Colab Compute Units at `~10–11 CU/h`).
  - Post-run `suite31_hw` (90p) + `OMR-NorthStar v0.3` (261p, 24 NC) evaluation: `~25–35 min` per arm on A100 (or local RTX 4080 SUPER after downloading checkpoints from HF).

---

## 2. Identifiers for Follow-Up Queries (Zero-Prior-Context Handoff)

Update the live session fields immediately upon launch and commit/push:

| Field | Value |
|---|---|
| **Experiment ID** | `2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone` |
| **Colab Slot / Runtime (Control)** | `TBD on launch` (`colab.exe` session ID / GPU type) |
| **Colab Slot / Runtime (Treatment)** | `TBD on launch` (`colab.exe` session ID / GPU type) |
| **HF Repo** | `gregoreesmaa/sheet-music-converter-omr` (Private Dataset Hub) |
| **HF Run Ledger** | `runs/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone.json` |
| **HF Checkpoints (Treatment)** | `checkpoints/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone/` |
| **HF Checkpoints (Control)** | `checkpoints/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone_ctrl_pro200m/` |
| **HF Evals** | `evals/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone_{suite31_hw,northstar_v03}.json` |
| **Local Staging / Eval Output Dir** | `D:\tmp\exp-v3-01-rebalanced-vision-backbone\` |
| **Local NorthStar Reports** | `D:\tmp\northstar-eval-runs-v0.3\exp_v3_01_{ctrl,treat}\` |
| **Local Suite31 Reports** | `D:\tmp\uni-omr-suite31-ood\exp_v3_01_{ctrl,treat}\` |

---

## 3. Exact Architectural Delta & Pre-Launch Implementation Checklist

Verified against `tmp-train/mvd/uni_omr_v2.py` at commit `5607901`:

| Component | Baseline Control (`iter16_pro200m` + `aniso_patch_merger=True`) | Treatment (`EXP-V3-01`: `v3_rebalanced_140m`) | Exact Code Location (`uni_omr_v2.py`) |
|---|---|---|---|
| `backbone_channels` | `(64, 128, 240, 448)` (`5.29M`) | `(96, 192, 320, 512)` (`7.97M`, or `9.44M` w/ `backbone_blocks=(1,2,4,4)`) | `UniOMRv2Config` (L472), `AnisotropicMusicBackbone` (L1183–1255) |
| `PatchMerger1x2` + `P2` packing | `PatchMerger1x2(d_model)`: `2*D -> D` on `/8` only | `PatchMerger1x2` with `2×1` vertical `P2 (/4)` sub-patch channel packing (`0` extra memory tokens; projected & fused into `/8 × /16` merged tokens) | `PatchMerger1x2` (L1562–1582), `HybridAxialMergerEncoder` (L2077–2078) |
| `n_dec_layers` | `12` | `8` | `UniOMRv2Config` (L460, L812) |
| `dec_ffn_mult` | `3.5` | `2.0` | `UniOMRv2Config` (L511, L814) |
| `yoco_cross_banks` | `3` banks: `(0, 3, 7)` (`yoco_cross_kv_heads=12`) | `6` banks: `(0, 1, 2, 4, 6, 7)` (`yoco_cross_kv_heads=6` to stay `<= 145M` infer) | `UniOMRv2Config` (L513, L602–606, L826), `UniOMRv2Net` (L4297–4340) |
| `dec_layers` params | `111.79M` | `54.57M` (`-57.22M` freed; `58.18M` if `yoco_cross_kv_heads=12`) | Measured via `UniOMRv2Net` at `5607901` |
| **Total / Infer Params** | `198.71M` total / `197.64M` infer | **`<= 145M` infer** (`143.10M` before `P2` sub-patch pack, target `~140–144.5M` after `P2` pack; `<= 145 MB` INT8 / `~285 MB` FP16) | `m.strip_aux_heads()` verified |

### Pre-Launch Code Tasks (Commit & Push Before Launching GPU Run)
1. **`tmp-train/mvd/uni_omr_v2.py`:**
   - Add opt-in `p2_subpatch_pack: bool = False` to `UniOMRv2Config` (default `False` for 100% backward compatibility with all existing `iter16`–`iter26b` checkpoints).
   - Wire `2×1` vertical `P2` (`/4` → `/8` vertical sub-patch pairs, horizontally downsampled `1×2` to `/16` with `0` extra memory tokens) into `PatchMerger1x2` / `HybridAxialMergerEncoder`.
   - Add `UniOMRv2Config.v3_rebalanced_140m()` preset encapsulating the exact `EXP-V3-01` deltas above and assert `infer_params <= 145_000_000` in unit tests.
2. **`tmp-train/mvd/train_uni_v2.py`:**
   - Expose `"v3_rebalanced_140m"` in `--preset` choices (`build_arg_parser()`, L6734–6748) and pass through to `UniOMRv2Config.v3_rebalanced_140m()`.
3. **CPU Unit Tests (`pytest`):**
   - Verify forward/backward shapes, `0` extra memory tokens vs `aniso_patch_merger=True`, `strip_aux_heads()` infer param count `<= 145M`, `6` YOCO cross-KV banks cache shape during autoregressive `decode_step`, and bit-exact backward compatibility on `iter16_pro200m`.

---

## 4. Required Training & Eval Data

- **Training Manifest:** `iter26` full-page manifest — local `D:\tmp\uni_fullpage_iter26.jsonl` (`43,722` verified rows) / corresponding HF Private Hub shard bundle on `gregoreesmaa/sheet-music-converter-omr`.
  - **License Confirmation:** 100% commercial-clean permissive sources only (`VARIANCE.md`-compliant); **ZERO** `CC-BY-NC` (`cvc-muscima`), **ZERO** BnF Gallica (`debussy-omr`), **ZERO** `openewld` EU-copyright rows.
- **Initialization:** **From scratch** (`--init-from` omitted on BOTH arms) so architectural capacity reallocation is tested cleanly without warm-start bias from `pro200m` weights.
- **Evaluation Benchmarks (STRICT — v0.2 retired):**
  1. **`suite31_hw` (90 pages):** `suite31_hw_manifest.json` (`31` printed + `14` real historical HW, `clean` + `photo`), reporting `HW11_valid` (`clean` & `photo`), `printed_clean/photo`, `hw_clean/photo`, `all45_clean/photo`, `DecOK%`, and step/page latency.
  2. **`OMR-NorthStar v0.3` (261 pages, 24/24 NC):** `--no-strict-validate` on `dev-v1`, reporting composite `NS`, `M_geom`, `Tier-W`, `CDR`, `RWP`, `ALS`, `HWM`, `CFR_HWM`, `24/24 NC`, and asserting `rust_pages == n_pages` (per `running-an-experiment` honesty guard).

---

## 5. Mandatory Pre-Launch 20-Step Perf Gate & Parity Gate

Before committing GPU hours to the 4,000-step run, activate `.agents/skills/optimize-training-perf/SKILL.md` on the Colab A100 runtime and record the 20-step gate results here:

| Gate Metric | Target | Control (`pro200m`) | Treatment (`EXP-V3-01`) |
|---|---|---|---|
| GPU Utilization | `>= 85%` | `TBD` | `TBD` |
| Data-Wait Fraction | `<= 15%` | `TBD` | `TBD` |
| Step Time (`s/step`) | Treatment `<=` Control | `TBD` | `TBD` |
| Throughput (`samples/s`, `tokens/s`) | Measured | `TBD` | `TBD` |
| Peak VRAM (`GB`) | `< 36 GB` (A100-40G) | `TBD` | `TBD` |
| Gradient / Loss Parity (no NaN/Inf) | PASS | `TBD` | `TBD` |

---

## 6. Exact Launch Commands & Hyperparameters

Both arms share **identical** manifest, seed (`42`), optimizer (`muon`, `lr=3e-4`, `wsd` schedule, `warmup_steps=300`), batch size (`batch_size=2`, `grad_accum=4` → eff. batch `8`), BF16 precision, `--gpu-ema-decay 0.99 --gpu-ema-every 1` (eliminates short-proxy EMA lag: `0.99^4000 = 3.9e-18`), and `--save-every-minutes 5.0`.

### Arm A — Matched From-Scratch Control (`iter16_pro200m` + `PatchMerger1x2`, 4,000 steps)
```bash
python3 -u tmp-train/mvd/train_uni_v2.py \
  --preset iter16_pro200m \
  --aniso-patch-merger \
  --fullpage-manifest /content/data/uni_fullpage_iter26.jsonl \
  --out-dir /content/out/exp_v3_01_ctrl_pro200m \
  --steps 4000 \
  --batch-size 2 \
  --grad-accum 4 \
  --optimizer muon \
  --lr 3e-4 \
  --lr-schedule wsd \
  --warmup-steps 300 \
  --weight-decay 0.01 \
  --bf16 \
  --grad-checkpoint \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --save-every-minutes 5.0 \
  --num-workers 4 \
  --seed 42
```

### Arm B — Treatment (`EXP-V3-01`: `v3_rebalanced_140m`, 4,000 steps)
```bash
python3 -u tmp-train/mvd/train_uni_v2.py \
  --preset v3_rebalanced_140m \
  --aniso-patch-merger \
  --fullpage-manifest /content/data/uni_fullpage_iter26.jsonl \
  --out-dir /content/out/exp_v3_01_treat_v3_140m \
  --steps 4000 \
  --batch-size 2 \
  --grad-accum 4 \
  --optimizer muon \
  --lr 3e-4 \
  --lr-schedule wsd \
  --warmup-steps 300 \
  --weight-decay 0.01 \
  --bf16 \
  --grad-checkpoint \
  --gpu-ema-decay 0.99 \
  --gpu-ema-every 1 \
  --save-every-minutes 5.0 \
  --num-workers 4 \
  --seed 42
```

*(Note: Zero secrets in CLI; `HF_TOKEN` is loaded from Colab Secrets / environment only for HF Hub sync.)*

---

## 7. 5-Minute Checkpointing, Ephemeral-VM HF Auto-Resume & Early Health Check

1. **5-Minute Atomic Local Checkpoints:** Both arms pass `--save-every-minutes 5.0`, writing atomic `.tmp` → `os.replace` snapshots for both RAW (`uni_omr_v2_latest.pt`) and EMA (`uni_omr_v2_latest_ema.pt`) checkpoints.
2. **Ephemeral-VM HF Sync & Auto-Resume (MANDATORY on Colab):**
   - **On startup:** Wrapper checks `gregoreesmaa/sheet-music-converter-omr` under `checkpoints/2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone[_ctrl_pro200m]/`. If `uni_omr_v2_latest.pt` exists, downloads it and automatically appends `--resume <local_latest_pt>` (restoring model, EMA, optimizer state, global step, and RNG).
   - **Rolling background sync:** Every `10–15 min` (and on `SIGTERM` / clean completion), uploads `uni_omr_v2_latest.pt`, `uni_omr_v2_latest_ema.pt`, milestone `step_004000[_ema].pt`, and `train.log` to HF Private Hub.
3. **Exact Manual Resume Command (if preempted):**
   ```bash
   python3 -u tmp-train/mvd/train_uni_v2.py \
     --preset v3_rebalanced_140m --aniso-patch-merger \
     --fullpage-manifest /content/data/uni_fullpage_iter26.jsonl \
     --out-dir /content/out/exp_v3_01_treat_v3_140m \
     --resume /content/out/exp_v3_01_treat_v3_140m/uni_omr_v2_latest.pt \
     --steps 4000 --batch-size 2 --grad-accum 4 --optimizer muon --lr 3e-4 \
     --lr-schedule wsd --warmup-steps 300 --bf16 --grad-checkpoint \
     --gpu-ema-decay 0.99 --gpu-ema-every 1 --save-every-minutes 5.0 \
     --num-workers 4 --seed 42
   ```
4. **Mandatory 3–5 Minute Early Health Check-In:** Within 3–5 min of launch, inspect live Colab logs and `nvidia-smi` to verify BF16 active, `GPU util >= 85%`, finite loss decreasing cleanly, `infer_params <= 145M` logged, and first 5-min checkpoint written without error.

---

## 8. Evaluation Gate & Hard Decision Tree

Evaluate **both RAW and EMA** `step_004000` checkpoints for both arms on `suite31_hw` (`90p`) and `OMR-NorthStar v0.3` (`261p`, `24/24` NC, asserting `rust_pages == n_pages`, zero missing prediction files). Compare best apples-to-apples checkpoint of Treatment vs Control:

- **`PROMOTE`** (lock into `UniOMRv3` from-scratch blueprint):
  - `suite31_hw` `HW11_valid` `>= Control + 2.0 pp` **OR** `OMR-NorthStar v0.3` `NS >= Control + 2.0` (with `HWM >= Control + 2.5`), **AND**
  - `infer_params <= 145M` (`<= 145 MB` INT8), **AND**
  - Equal or faster training step time (`s/step_treat <= s/step_ctrl`).
- **`ITERATE`** (spawn `EXP-V3-01b` with `n_dec_layers=10` and `depends_on: ["2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone"]`):
  - Vision clearly improves (`HW11_valid >= Control + 1.5 pp`), **BUT** 8-layer slim decoder regresses on dense polyphony / multi-voice measures (test `n_dec_layers=10`, `dec_ffn_mult=2.0`, `yoco_cross_banks=(0, 1, 3, 5, 7, 9)`).
- **`DISCARD`** (close cleanly, do not adopt into `UniOMRv3`):
  - `NS < Control + 0.5` **AND** `HW11_valid < Control + 0.5 pp`.

Upon completion, immediately activate `.agents/skills/experiment-finished/SKILL.md` (write `OUTCOME.md`, verify Colab VM stopped, run `learn-from-suite31` / `learn-from-northstar` forensic scouts, commit & push).
