# PLAN — EXP-V3-04: Real-Pixel `SystemLayoutDetector`, `SysStaffBarHead` & Soft 2D Cross-Attention Band Bias

- **Experiment ID:** `2026-12-06T13-28-exp-v3-04-system-layout-cursor-band` (`EXP-V3-04`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` (immediately eligible for any free Colab A100 slot)
- **Baseline Commit:** `5607901` (`master`)
- **Validation Protocol:** Matched **3,000-step Colab A100 warm-start proxy** from `iter26b_s2 step_004000_ema.pt` (zero-init band bias) vs. `iter26b_s2` control (`4k -> 6k` SFT trajectory on identical `iter26` `43,722`-row data).
- **Benchmark Anchor (STRICT):** **NorthStar v0.3 (`261p`, `24/24` NC, `--no-strict-validate` on dev-v1)** + **`suite31_hw` (`90p`, `clean` + `photo`) ONLY**.

---

## 1. Single Variable & Architectural Specification

### What Is Replaced (Baseline `UniOMRv2` at `5607901`)
- `SysYHead` (`tmp-train/mvd/uni_omr_v2.py:2317`) supervised by `build_sys_y_targets` (`tmp-train/mvd/train_uni_v2.py:2650`), which assigns every `<sys>` a synthetic uniform ramp `y = (sys_idx + 0.5) / n_systems` blind to real page margins, titles, or variable system heights.
- `SysCountHead` (`tmp-train/mvd/uni_omr_v2.py:2335`), which regresses `N_sys` from flat global mean+max pooled encoder memory.

### What Replaces It (4 Tightly Coupled Components = 1 Layout-Cursor Variable)

1. **Real-Pixel `SystemLayoutDetector` (`+1.6M` params, 1D vertical conv + 2-layer DETR):**
   - Horizontally row-pools `mem_final` (`d=768`, mean+max) fused with row-pooled `p3 (/8)` / `staff_seg` vertical profiles (extending `StructureVerifyHead`'s `H/8` 1D-conv profile pattern at `uni_omr_v2.py:1085`) into a 1D vertical sequence projected to `d_det = 256`.
   - Applies a 3-block dilated 1D vertical conv stack (`k=7, dilation=1,2,4`) followed by a 2-layer DETR decoder (`Q = 20` learned system-slot queries, `d_det = 256`, `n_heads = 8`, `FFN = 1024`), sorted top-to-bottom by predicted `y_c = 0.5 * (y_top + y_bot)`.
   - Emits per-slot real-pixel normalized coordinates `(y_top, y_bot, x_l, x_r) ∈ [0, 1]^4` and validity logit `p_valid` (system count = `sum(sigmoid(p_valid) > 0.5)` with soft count loss on `sum(p_valid)` for `neg_control` `0`-system precision).
   - Supervised via Hungarian bipartite matching (`L1 + 1D GIoU` on `(y_top, y_bot)` + `L1` on `(x_l, x_r)` + focal BCE on `p_valid`) using real pixel system-box sidecars from rendered/synth-HW manifests and DP-Radon/staff-seg boxes on real HW.

2. **`SysStaffBarHead` (Training-Only Auxiliary, `0%` Inference Cost):**
   - Attached to decoder hidden states at each `<sys>` token (and `<bos>` for system `0`), predicting `(n_staves, n_bars)` for the upcoming system via a lightweight 2-layer MLP (`RMSNorm -> Linear -> SiLU -> Linear(2)`).
   - Supervised with Smooth-L1 / count CE against exact `<sys>`-segmented `bekern-full` staff-count (`**kern` spine count) and barline-count (`=`) targets.
   - Disabled (`skipped`) at inference time → **strictly `0%` inference latency / VRAM overhead**.

3. **Soft Gaussian 2D `(y_sys, x_bar)` Cross-Attention Band Bias (`+144` params in `CoordKey-CA`, Zero-Init Residual):**
   - Wired directly into `GroupedQueryAttention.forward` (`tmp-train/mvd/uni_omr_v2.py:3387`) cross-attention layers (`12` decoder layers × `12` heads = `144` learnable scalars; optional separate `x_bar` horizontal cursor weight shared per layer or folded into the per-head 2D bias).
   - Tracks active system index `k(t)` (incremented on `<sys>`) and normalized bar progress `x_bar(t)` within the active system (`[x_l, x_r]`), adding a soft 2D Gaussian additive logit bias for memory token `j` at `(y_j, x_j)`:
     $$\Delta A_{h,\ell}(t, j) = -g_{h,\ell} \cdot \left[\frac{\operatorname{ReLU}\!\big(\max(y_{\text{top},k(t)} - y_j,\; y_j - y_{\text{bot},k(t)})\big)^2}{\sigma_{y,k}^2 + \epsilon} + \beta_x \cdot \frac{(x_j - x_{\text{bar}}(t))^2}{\sigma_{x,k}^2 + \epsilon}\right]$$
     where `g_{h,l} = softplus(alpha_{h,l}) - softplus(alpha_0)` is **exact zero-initialized** (`g_{h,l} = 0.0` at step `0`, clamped `>= 0`), `sigma_{y,k} = 0.25 * (y_bot - y_top)`, and `sigma_{x,k} = 0.35 * (x_r - x_l)`.
   - **Zero-Init Parity Guarantee:** At step `0`, `Delta A == 0` identically, so warm-starting from `iter26b_s2 4k` produces bit-equivalent forward logits (`max abs diff < 1e-5`) before gradients activate the band bias.
   - **ONNX/WebGPU Safe:** Pure elementwise `ReLU`, arithmetic, and additive `attn_mask` bias; zero custom ops or dynamic control flow.

4. **Training-Only Guided Cross-Attention Box Supervision (`0%` Inference Cost):**
   - On the middle-to-upper cross-attention layers (`layers 4..11`), computes an auxiliary out-of-band attention mass penalty: mean attention weight falling outside the active system's real GT `[y_top - margin, y_bot + margin]` band (`margin = 0.03`), weighted by `lambda_guide = 0.10`.
   - Zero cost at inference; prevents heads from drifting to adjacent systems even when `g_{h,l}` is small early in training.

### Direct Plug-In to From-Scratch `UniOMRv3`
- Every component above operates strictly on `(mem_final, p3, staff_seg_logits)` and standard `CoordKey-CA` additive `attn_mask` tensors — **zero `UniOMRv2`-specific hacks**.
- If `PROMOTE`d, the exact `SystemLayoutDetector` + `SysStaffBarHead` + 2D `CoordKey-CA` band bias + guided-CA loss drop straight into from-scratch `UniOMRv3` (`--use-sys-layout-v3`) with no warm-start progressive-unfreeze needed (trained end-to-end from step 0 with a 500-step linear ramp on `lambda_guide` and band bias).

---

## 2. Platform Chosen & Rationale

- **Platform:** **Google Colab A100 (`40 GB` / `80 GB`, BF16 native — strictly ZERO L4 fallback)**, session `exp-v3-04-syslayout`.
- **Progressive Schedule (`3,000` steps total):**
  - **Phase A (`steps 0 -> 500`):** Freeze backbone/encoder/decoder core; warm up `SystemLayoutDetector` (`+1.6M`) + `SysStaffBarHead` so predicted `(y_top, y_bot, x_l, x_r, p_valid)` boxes converge cleanly before unfreezing cross-attention band bias (`~12 min` on A100).
  - **Phase B (`steps 500 -> 3,000`):** Unfreeze full model + zero-init 2D `(y_sys, x_bar)` band bias + guided cross-attention supervision (`2,500` steps, `eff_bs = 16`, `BF16`, `trunk_lr_mult = 0.3`, `~1.8 h` on A100).
  - **Total Budget:** **`~2.0 h` wall-clock on Colab A100 (`~20–24 CU`)**.
- **Mandatory Pre-Launch 20-Step Perf Gate (`.agents/skills/optimize-training-perf/SKILL.md`):**
  - Run `--steps 20 --log-every 1 --eval-every 999999` on fresh Colab A100 launch before committing to the `3,000`-step run.
  - Pass criteria: `GPU util >= 85%`, `data-wait <= 15%`, steady-state `steps/s >= 0.24` (A100), peak VRAM `<= 36 GB`, finite losses (`det_l1`, `det_giou`, `sys_staff_bar`, `guide_ca`, `ce`), `0` NaNs, and **step-0 Parity Gate** confirming zero-init band bias matches `iter26b_s2 4k` logits within `< 1e-4`.
  - **Hard Guards:** **NO `--channels-last`**, **NO `--torch-compile`**, `--no-cudnn` if run locally on Windows, and `--gpu-ema-decay 0.992 --gpu-ema-every 1` (prevents short-proxy EMA lag on a 3,000-step run; evaluate BOTH raw and EMA).

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session Name:** `exp-v3-04-syslayout` *(record live session/instance ID here upon launch)*
- **Local Staging / Eval Dir:** `D:\tmp\exp-v3-04-syslayout\`
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-28-exp-v3-04-system-layout-cursor-band.json`
  - Rolling & milestone checkpoints: `checkpoints/exp_v3_04_syslayout/` (`latest/` every `5–10 min` + `milestones/step_000500_det.pt`, `step_001500_ema.pt`, `step_003000_raw.pt`, `step_003000_ema.pt`)
  - Eval JSONs:
    - `evals/2026-12-06T13-28-exp-v3-04-syslayout_northstar_v03.json`
    - `evals/2026-12-06T13-28-exp-v3-04-syslayout_suite31_hw.json`

---

## 4. Required Training & Eval Data

- **Warm-Start Checkpoint:** `checkpoints/iter26b_s2/milestones/step_004000_ema.pt` (strictly `bekern-full` `pro200m`, `iter26` Pure-CE + SysStruct base: `NS = 54.17`, `M_geom = 70.58`, `HWM = 43.16`, `24/24 NC PASS`).
- **Training Dataset (`iter26` Strict `VARIANCE.md v4` `EXIT 0` — `43,722` Rows):**
  - Base shards: `datasets/iter25_shards/shards/*.tar` (`13` shards, `25,453` rows)
  - Delta shards: `datasets/iter26_delta_shards/shards/*.tar` (`10` shards, `5.00 GB`, `18,269` rows)
  - Manifest: `datasets/iter26_delta_shards/uni_fullpage_iter26_colab.jsonl` (`43,722` rows, `v11_iter26` stratification, `2.53%` `neg_control`)
  - Real-pixel system-box sidecar: `datasets/iter26_delta_shards/sysboxes_iter26.jsonl` (exact `(y_top, y_bot, x_l, x_r)` boxes from render/synth-HW metadata + DP-Radon/staff-seg boxes for real HW; rows lacking valid boxes use mask-ignored detector loss while keeping CE active).
  - **License & Leak Compliance:** 100% permissive commercial allowlist (`PDM 1.0` / `CC0` / `CC-BY` / `MIT` / synthetic); **ZERO** `CC-BY-NC`, **ZERO** BnF Gallica in training, **ZERO** `suite31_hw` / `NorthStar v0.3` overlap.
- **Evaluation Packs (ONLY):**
  - **NorthStar v0.3 (`261p`, `24/24` NC):** `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (`--no-strict-validate` on dev-v1)
  - **`suite31_hw` (`90p` = 45 pieces × `clean`/`photo`):** `data-gen/score-corpus/suite31/suite31_hw_manifest.json`

---

## 5. Exact Launch Command & Hyperparameters

```powershell
# 0. Pre-launch 20-step perf + step-0 parity gate (Colab A100)
python -u tmp-train/mvd/train_uni_v2.py `
  --preset iter16_pro200m `
  --init-from /content/ckpts/iter26b_s2_step_004000_ema.pt `
  --manifest /content/data/uni_fullpage_iter26_colab.jsonl `
  --sysbox-sidecar /content/data/sysboxes_iter26.jsonl `
  --stratified-preset v11_iter26 `
  --no-use-sys-y-aux --no-use-sys-count-aux `
  --use-sys-layout-detector --sys-det-queries 20 --sys-det-dim 256 --sys-det-layers 2 `
  --use-sys-staff-bar-head --sys-staff-bar-weight 0.25 `
  --use-coordkey-2d-band-bias --band-bias-zero-init --band-x-weight 0.25 `
  --use-guided-ca-box-loss --guided-ca-weight 0.10 --guided-ca-layers 4-11 `
  --freeze-core-steps 500 `
  --steps 20 --log-every 1 --eval-every 999999 `
  --eff-bs 16 --lr 1.5e-4 --trunk-lr-mult 0.3 --bf16 `
  --out-dir /content/out/exp-v3-04-perf-gate

# 1. Full 3,000-step matched A100 warm-start proxy (Phase A 0->500 det warmup, Phase B 500->3000 joint)
python -u tmp-train/mvd/train_uni_v2.py `
  --preset iter16_pro200m `
  --init-from /content/ckpts/iter26b_s2_step_004000_ema.pt `
  --manifest /content/data/uni_fullpage_iter26_colab.jsonl `
  --sysbox-sidecar /content/data/sysboxes_iter26.jsonl `
  --stratified-preset v11_iter26 `
  --no-use-sys-y-aux --no-use-sys-count-aux `
  --use-sys-layout-detector --sys-det-queries 20 --sys-det-dim 256 --sys-det-layers 2 `
  --use-sys-staff-bar-head --sys-staff-bar-weight 0.25 `
  --use-coordkey-2d-band-bias --band-bias-zero-init --band-x-weight 0.25 `
  --use-guided-ca-box-loss --guided-ca-weight 0.10 --guided-ca-layers 4-11 `
  --struct-token-loss-weight 3.0 --text-aux-loss-weight 0.75 --expr-token-loss-weight 1.5 `
  --kl-lock-weight 0.25 `
  --freeze-core-steps 500 `
  --steps 3000 --eff-bs 16 --lr 1.5e-4 --trunk-lr-mult 0.3 `
  --gpu-ema-decay 0.992 --gpu-ema-every 1 `
  --require-bekern-full-gt --bf16 --save-every-minutes 5.0 `
  --milestone-steps 500,1500,3000 `
  --out-dir /content/out/exp-v3-04-syslayout

# 2. Post-Run Apples-to-Apples Eval (compare BOTH step_003000_raw.pt and step_003000_ema.pt!)
.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_northstar_infer.py `
  --ckpt D:\tmp\exp-v3-04-syslayout\step_003000_ema.pt `
  --pack-manifest D:\tmp\northstar-eval-pack-v0.3\manifest.json `
  --no-strict-validate --max-dim 1536 --max-len 6144 `
  --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn `
  --out-dir D:\tmp\northstar-eval-runs-v0.3\exp_v3_04_3k_ema

.\.venv\Scripts\python.exe -u tmp-train/mvd/eval_uni_suite31.py `
  --ckpt D:\tmp\exp-v3-04-syslayout\step_003000_ema.pt `
  --manifest data-gen/score-corpus/suite31/suite31_hw_manifest.json `
  --max-dim 1536 --max-len 4096 `
  --use-grammar --use-mtp-spec --oemer-dewarp --suppress-early-eos --bf16 --no-cudnn `
  --out D:\tmp\uni-omr-suite31-ood\exp_v3_04_3k_ema\report.json
```

---

## 6. 5-Minute Checkpointing & Remote HF Auto-Resume Plan

- `--save-every-minutes 5.0` writes `latest_raw.pt` and `latest_ema.pt` atomically via `*.tmp -> os.replace` (storing model, EMA, optimizer, scheduler, step counter, and progressive-unfreeze phase).
- **Colab Ephemeral-VM HF Auto-Resume (MANDATORY):**
  - On startup, the remote launcher checks `gregoreesmaa/sheet-music-converter-omr` at `checkpoints/exp_v3_04_syslayout/latest/`; if found, it downloads and passes `--resume` automatically.
  - A background sync loop pushes rolling checkpoints to HF every `10–15 min` plus milestones (`500`, `1500`, `3000`), and registers `SIGTERM` / `atexit` final flush hooks so VM preemption never loses `> 10 min` of A100 work.
- **Manual Resume Command:** Re-run Step 1 above with `--resume` appended (preserving identical hyperparameters and seed).

---

## 7. Evaluation Gate & Hard Decision Tree

Evaluate **both** `step_003000_raw.pt` and `step_003000_ema.pt` on **NorthStar v0.3 (`261p`, `24/24` NC)** and **`suite31_hw` (`90p`)** against the matched `iter26b_s2` control (`iter26b_s2 4k/6k` EMA). Verify `rust_pages == n_pages` (zero silent Python fallback), `0` missing NC prediction files, and `< 3%` inference latency overhead (`SysStaffBarHead` and guided-CA loss disabled at inference).

- **`PROMOTE` (All Conditions Required):**
  1. NorthStar v0.3 **`dropped_system <= 2.5%`** (down from `5.06%–6.33%` baseline).
  2. NorthStar v0.3 **`CFR_HWM <= 15.0%`** (down from `25.0%–30.0%` baseline).
  3. NorthStar v0.3 **`NS >= baseline + 2.0`** pts (against matched `iter26b_s2` control).
  4. **`24/24 NC PASS` (`NMHR = 0.0%`)** AND **`0/0` truncations / `no_eos`**.
  - **Action:** Lock `SystemLayoutDetector` + `SysStaffBarHead` + Soft 2D `(y_sys, x_bar)` Band Bias + Guided-CA box loss into default `UniOMRv3` architecture and next flagship SFT+RLVR iteration; verify ONNX/WebGPU export parity.

- **`ITERATE`:**
  - `dropped_system` drops **`>= 2.0 pp`**, **but** forensic inspection shows the fixed Gaussian band width `sigma_y = 0.25 * (y_bot - y_top)` is too tight on tilted, perspective-warped, or curved manuscript pages (clipping top/bottom notes or hurting `delta_hwm_photo`).
  - **Action:** Immediately queue `EXP-V3-04b` (`depends_on: ["2026-12-06T13-28-exp-v3-04-system-layout-cursor-band"]`) making `(sigma_y, sigma_x)` **predicted per system** by `SystemLayoutDetector` (with softplus lower bound + mild tilt-aware vertical padding) and re-verify on the same 3,000-step A100 protocol.

- **`DISCARD`:**
  - `dropped_system` does **NOT** drop by `>= 1.5 pp` **AND** NorthStar v0.3 `NS < baseline + 0.5`.
  - **Action:** Discard the 2D cursor-band stack cleanly, document root cause in `OUTCOME.md`, and keep `iter26b_s2`'s lightweight `SysYHead`/`SysCountHead` (or `StructureVerifyHead`) without adding the `+1.6M` detector overhead to `UniOMRv3`.
