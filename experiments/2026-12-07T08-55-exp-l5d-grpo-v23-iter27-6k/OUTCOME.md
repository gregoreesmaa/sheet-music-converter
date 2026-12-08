# OUTCOME — `2026-12-07T08-55-exp-l5d-grpo-v23-iter27-6k` (`EXP-L5d`)

- **Verdict:** **`DISCARD`** — Post-WSD `v23` Dr. GRPO (`200_ema` & `400_ema`) on top of the cooled **`iter27_s2 step_006000_ema.pt`** champion (`NS v0.3 = 59.88`) degraded monotonically across RLVR steps (`59.88 -> 57.79 -> 55.59`, `-4.29 NS` at `400_ema`), pushing `HWM CFR` from `15.00% -> 25.00%` (`+10.00 pp`) and dropping `HW11_valid_clean` (`0.5792 -> 0.5591`, `-2.01 pp`). Alongside `EXP-L6c` (`DISCARD`), this conclusively confirms that post-WSD proxy RLVR degrades calibrated `NS ~60` SFT weights.
- **Completed:** `2026-12-08` (`02:26` local)
- **Base Checkpoint:** `iter27_s2 step_006000_ema.pt` (`NS v0.3 = 59.88`, `HWM = 46.46 / 15.00% CFR`, `HW11_valid = 0.5792 / 0.4937`, `90/90 = 100.0%` DecOK)
- **Evaluation Hardware:** Local RTX 4080 SUPER (`Agent 2`), **OMR-NorthStar v0.3 (`261p`, `24/24` NC)** + **`suite31_hw` (`90p`)**.

---

## 1. Apples-to-Apples Results (`NorthStar v0.3` `261p` & `suite31_hw` `90p`)

| Metric | `iter27_s2 6k` Base (CHAMP) | `EXP-L5d 200_ema` | **`EXP-L5d 400_ema` (FINAL)** | Delta (`400` vs Base) |
|---|---:|---:|---:|---:|
| **NorthStar v0.3 Composite `NS`** | **`59.88`** | `57.79` (`-2.09`) | **`55.59`** | **`-4.29`** |
| **`M_geom`** | **`71.19`** | — | `69.72` | `-1.47` |
| **`Tier-W`** | **`65.26`** | — | `63.96` | `-1.30` |
| **`CDR` Q / CFR** | **`78.13`** / `15.79%` | — | `76.84` / `15.79%` | `-1.29` / `0.00 pp` |
| **`ALS` Q / CFR** | **`90.09`** / `0.00%` | — | `90.01` / `0.00%` | `-0.08` / `0.00 pp` |
| **`RWP` Q / CFR** | **`78.56`** / `13.92%` | — | `75.95` / **`11.39%`** | `-2.61` / `-2.53 pp` |
| **`HWM` Q / CFR** | **`46.46`** / **`15.00%`** | — | `44.97` / **`25.00%`** | `-1.49` / **`+10.00 pp`** |
| **`20c_21c`** | — | — | `55.38` | — |
| **`S_note` / `S_struct` / `S_expr`** | `— / — / 0.6091` | — | `0.8261 / 0.8868 / 0.6068` | `S_expr -0.0023` |
| **`24/24 NC` / `trunc` / `py_fallback`** | **`24/24` / `0` / `0`** | `24/24` | **`24/24` / `0` / `0`** | PASS |
| **`suite31_hw` `PR` (clean / photo)** | **`0.9428 / 0.9410`** | `0.9388 / 0.9368` | `0.9397 / 0.9370` | `-0.31 / -0.40 pp` |
| **`suite31_hw` `HW11_valid` (clean / photo)** | `0.5792 / 0.4937` (`100%` DecOK) | **`0.5860`** (clean ATH!) / `0.4866` (`90.9%` photo DecOK) | `0.5591 / 0.4879` (`100%/100%` DecOK) | `-2.01 / -0.58 pp` |
| **`suite31_hw` `HW14` (clean / photo)** | **`0.4743 / 0.4062`** | **`0.4792`** / `0.4006` | `0.4585 / 0.4026` | `-1.58 / -0.36 pp` |
| **`suite31_hw` `All42_valid` (clean / photo)** | **`0.8476 / 0.8239`** | `0.8464 / 0.8189` | `0.8400 / 0.8194` | `-0.76 / -0.45 pp` |

---

## 2. Root Cause & Verdict-Driven Next Action

- **Conclusive 2-for-2 Proof (`EXP-L6c` + `EXP-L5d`):** Both `RLVR-Next` (`EXP-L6c`, `-1.77 NS`) and `v23` Dr. GRPO (`EXP-L5d`, `-4.29 NS`) degrade a cooled `NS ~60` SFT checkpoint (`iter27_s2 6k`, `15%` HWM CFR, `100%` DecOK). Proxy-reward RLVR introduces probability drift and `rest_bar_excess` (`0 -> 23/43` on `HW11_valid` at `400_ema`) once SFT has already solved the catastrophic collapse regime.
- **Action:**
  1. **`DISCARD` `EXP-L5d`** — keep **`iter27_s2 step_006000_ema.pt`** (`NS 59.88`, live `117.82 MB` `int4_sym_b64` WebUI) as #1 undefeated champion.
  2. Focus 100% of GPU compute on **Pure SFT + WSD Cooldown** (`iter28_s2` `step_002000_ema.pt` evaluating now -> `iter29+` fed by certified zero-bug `EXP-D28`/`EXP-D29` `hw_sim` + verified `real_hw_gold`).

---

## 3. Artifacts

- **NorthStar v0.3 Reports:**
  - `200_ema`: `D:\tmp\northstar-eval-runs-v0.3\exp_l5d_200_ema\report.json`
  - `400_ema`: `D:\tmp\northstar-eval-runs-v0.3\exp_l5d_400_ema\report.json`
- **`suite31_hw` Reports:**
  - `200_ema`: `D:\tmp\uni-omr-suite31-ood\exp_l5d_200_ema\report.json`
  - `400_ema`: `D:\tmp\uni-omr-suite31-ood\exp_l5d_400_ema\report.json`
