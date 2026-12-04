# PLAN — `EXP-M1`: Val-Slice Relative-Excess DoReMi Dynamic Domain Sampling (`2026-12-04T16-20-exp-m1-val-doremi-sampling`)

- **Experiment ID:** `EXP-M1` (`2026-12-04T16-20-exp-m1-val-doremi-sampling`)
- **Tier:** Tier 1 — Online Data-Mixing & Curriculum Optimization (Sub-Shift 3B)
- **Status:** `PLANNED (2k-4k A/B vs STATIC V10_ITER24)`
- **Code Module:** `tmp-train/mvd/online_doremi_sampler.py` (`ValSliceDoReMiController` + `build_piece_disjoint_val_slice`)
- **Dependencies:** `datasets/iter24/` (`bekern-full` manifest + shards on HF), `iter24_s2` static `V10_ITER24` control arm

---

## 1. Hypothesis & Mathematical Design

Static hand-tuned domain weights (`STRATIFIED_FULLPAGE_WEIGHTS_V10_ITER24`) cannot adapt as different domains saturate at different rates during `iter24`/`iter25` SFT (e.g. `legacy_printed` saturates quickly while `real_hw_archival`, `orchestral_8plus`, and `synth_hw_3plus` retain high excess validation loss). However, naive training-loss DoReMi is vulnerable to noise-chasing on pseudo-labels (`real_hw_pseudo`) and collapsing negative-control abstention (`neg_control`).

`EXP-M1` runs a clean **Val-Slice Relative-Excess DoReMi** A/B test (`2,000–4,000` steps, identical `iter24` data and `eff_bs=16`) against static `V10_ITER24`:

1. **8-Bucket Partition:**
   - **2 Exogenous Fixed Buckets (sum = `0.135`, never adapted by DRO):**
     `neg_control = 0.070`, `real_hw_pseudo = 0.065`.
   - **6 Learnable Clean Buckets (sum = `W_DRO = 0.865`, initialized at `V10_ITER24`):**
     | Bucket | Init (`V10_ITER24`) | Box Constraint `[l_d, u_d]` |
     |---|---|---|
     | `real_hw_archival` | `0.045` | `[0.035, 0.100]` |
     | `synth_hw_3plus` | `0.290` | `[0.180, 0.380]` |
     | `synth_hw_1_2` | `0.180` | `[0.100, 0.250]` |
     | `orchestral_8plus` | `0.080` | `[0.050, 0.150]` |
     | `printed_tails` | `0.030` | `[0.020, 0.070]` |
     | `legacy_printed` | `0.240` | `[0.180, 0.300]` |
2. **Piece-Disjoint Clean Val Slices:**
   - Built via `build_piece_disjoint_val_slice()`: `min(32, max(16, floor(0.05 * N_d)))` rows per clean bucket, strictly piece-disjoint from training rows, with **zero `real_hw_pseudo`** and **zero `neg_control`**.
3. **Update Rule (every `250` steps using EMA weights $\theta_{\text{EMA}}$):**
   - Relative excess: $e_d = \text{clip}\!\left(\frac{L_{\text{val}}(\theta_{\text{EMA}}, d) - L_{\text{ref}}(d)}{\max(L_{\text{ref}}(d), 0.10)},\ -1.0,\ +1.0\right)$
   - EMA smoothing ($\beta = 0.80$): $\bar{e}_d \leftarrow 0.80\,\bar{e}_d + 0.20\,e_d$
   - Multiplicative step ($\eta = 0.15$): $\tilde{w}_d = w_d \exp(0.15\,\bar{e}_d)$
   - Water-filling KL box-simplex projection onto $\{l_d \le w_d \le u_d,\ \sum_d w_d = 0.865\}$.
   - Checkpoint-serializable via `controller.state_dict()` / `load_state_dict()`.

---

## 2. Controlled A/B Arms & Compute Budget

| Arm | Sampling Schedule | Warm-Start & Data | Steps |
|---|---|---|---|
| **Arm A (Control)** | Static `STRATIFIED_FULLPAGE_WEIGHTS_V10_ITER24` | `iter23_s2 2k` EMA + `datasets/iter24/` | `2,000` (extend to `4,000` if close) |
| **Arm B (Val-DoReMi)** | `ValSliceDoReMiController` ($\beta=0.80, \eta=0.15$, updates every `250` steps on piece-disjoint clean val slices) | Identical `iter23_s2 2k` EMA + `datasets/iter24/` (val pieces held out identically) | `2,000` (extend to `4,000` if gate cleared) |

- **Platform:** **Google Colab `H100 -> A100`** (BF16 native; `NO --torch-compile`, `NO --channels-last`).
- **Budget:** `~18–25 CU` for Arm B (`2k–4k` steps; Arm A reuses `iter24_s2` control run).
- **Mandatory 20-Step Pre-Launch Perf Gate:** Verify val-slice evaluation overhead `< 3%` of wall-clock time, `GPU util >= 85%`, `data-wait <= 15%`, `0` NaNs, and exact `state_dict()` checkpoint resume parity.

---

## 3. Identifiers for Follow-Up Queries

- **Colab Session:** `exp-m1-val-doremi-sampling`
- **Local Eval Output Dir:** `D:\tmp\exp-m1-val-doremi-sampling\`
- **Hugging Face Repo (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-04T16-20-exp-m1-val-doremi-sampling.json`
  - Checkpoints: `checkpoints/exp_m1_val_doremi/`
  - Eval JSONs: `evals/2026-12-04T16-20-exp-m1-val-doremi_{ns_v03,suite31_hw}.json`

---

## 4. Falsifiable Evaluation Gate & Decision Tree

Evaluate both arms at `2,000` (and `4,000`) steps on **NorthStar v0.3 (`261p`)** + **`suite31_hw` (`90p`)**:

- **PROMOTE:** Arm B beats Static `V10_ITER24` by `>= +1.0 NS v0.3` OR `>= +1.5 pp` on `HW11_valid` / `HWM` with `<= 0.5 pp` regression on `CDR`/`RWP` and `24/24` NC PASS → adopt `ValSliceDoReMiController` as the default dynamic sampler for `iter25+` flagship runs.
- **ITERATE:** Weights oscillate at box boundaries or move too slowly → tune $\eta \in \{0.08, 0.25\}$ or update cadence (`250 -> 500` steps) in a follow-up proxy.
- **DISCARD:** Arm B is within `±0.3 NS` of Static `V10_ITER24` with no HW/orchestral tail lift → keep simpler static `V10_ITER24` and log learned final weights as a static prior reference.
