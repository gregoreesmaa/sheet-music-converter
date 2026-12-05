# OUTCOME — `EXP-L5`: Proven Verifier-`v23` Dr. GRPO/RLVR on `iter24_s2 step_006000_ema.pt` (`2026-12-05T03-45-exp-l5-grpo-v23-iter24-6k`)

- **Verdict:** **`ITERATE` (Validated `+2.53 NS` / `-5.0 pp CFR_HWM` / `24/24 NC PASS` over `iter24_s2 6k` & `+8.44 NS` over `EXP-L4`; superseded by stronger `EXP-L5b` [`NS 55.06`] on `iter25_s2 6k` and active `EXP-L6-Unified` on 10k pure-HW)**
- **Date Closed:** `2026-12-05`
- **Training Platform:** Google Colab Slot 1 (`NVIDIA A100` 40 GB, stopped cleanly at `400`-step cap per 4/4 RLVR post-mortem, saving ~`20 CU`)
- **Warm-Start:** `checkpoints/iter24_s2/milestones/step_006000_ema.pt` (`NS 51.26`, `Tier-W 55.48`, `24/24 NC`, `HWM 38.96 / 30.0% CFR`)
- **Recipe:** Proven `EXP-L3` Verifier-`v23` Dr. GRPO (`--verifier-version v23 --enable-v23-struct-rewards --grad-accum 2 --dr-grpo --zero-var-skip --hw-curriculum --photo-aug-prob 0.50 --unlabeled-frac 0.30 --kl-beta 0.05 --lr 4e-6`)
- **Eval Protocol:** OMR-NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) on Local RTX 4080 SUPER

---

## 1. Apples-to-Apples Milestone Progression (`iter24_s2 6k` Base vs `EXP-L4` vs `EXP-L5` `200 / 400`)

| Checkpoint | `NS v0.3` (`261p`) | `Tier-W` | `M_geom` | `24/24` NC | `CDR` (`CFR`) | `ALS` (`CFR`) | `RWP` (`CFR`) | `HWM` (`CFR_HWM`) | `20c_21c` (`CFR`) | `suite31_hw` `HW11_valid` (c/p) | `PR` (c/p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter24_s2 6k` (Base) | `51.26` | `55.48` | — | `24/24` | `77.40` | `89.73` (`2.33%`) | `76.39` (`15.19%`) | `38.96` (`30.0%`) | `61.47` | `0.5116 / 0.4380` | — |
| `EXP-L4 step_000050` (`v24_clean`, `DISCARD`) | `45.35` (`-5.91`) | — | — | — | — | (`11.63%`) | — | (`45.0%`) | — | `0.4858 / 0.4270` | — |
| `EXP-L5 step_000200.pt` | `51.28` (`+0.02`) | `60.26` (`+4.78`) | — | **`24/24`** | `78.85` (`16.84%`) | **`0.00%`** | `77.56` (`12.66%`) | `38.35` (`30.0%`) | **`64.09`** (`27.5%`) | `0.4892 / 0.4147` | `0.9399 / 0.9304` |
| **`EXP-L5 step_000400.pt` (400-Cap Peak)** | **`53.79`** (`+2.53`) | **`61.72`** (`+6.24`) | `68.41` | **`24/24`** | **`78.99`** (`14.74%`) | `88.63` (**`0.00%`**) | `76.96` (`12.66%`) | **`40.65`** (**`25.0%`**) | `63.43` (**`25.0%`**) | **`0.5170 / 0.4330`** | `0.9385 / 0.9363` |

---

## 2. Key Takeaways & Next Action

1. **Decisive Causal Confirmation of `v23` Anti-Collapse Verifier Over `v24_clean`:**
   - Starting from the exact same `iter24_s2 6k` checkpoint where `EXP-L4` (`v24_clean`) collapsed **`-5.91 NS`** (`45.35`), `EXP-L5` (`v23` Dr. GRPO) gained **`+2.53 NS`** (`53.79`, **`+8.44 NS`** over `EXP-L4`), boosted `Tier-W` by **`+6.24`** (`61.72`), achieved **`0.00% CFR` on ALS**, cut `CFR_HWM` `30% -> 25%`, achieved an all-time low **`25.0% CFR` on `20c_21c`**, and kept **`24/24 NC PASS (0.0% NMHR)`** with `0` truncations and `0%` hallucination loops.
2. **Superseded by Stronger Base + `RLVR-Next` Stack:**
   - `EXP-L5b` (same `v23` recipe on `iter25_s2 6k`) already beat `EXP-L5` cleanly (`NS 55.06`, `M_geom 69.91`, `Tier-W 66.31`, `HW11v 0.5252/0.4658`).
   - Active **`EXP-L6-Unified`** (`DAPO + DensePRM + MVSC + PolicyEMA + expr-preserve 0.25` on `10,000` pure-HW pages from `iter25_s2 4k` EMA) is running live on Colab Slot 1 A100 to break past the `1,500`-page `v23` ceiling.

---

## 3. Artifacts & Storage Hygiene

- Permanently archived on HF: `checkpoints/exp_l5_grpo_v23_iter24_6k/step_{000200,000400}.pt` (also pulled locally to `D:\tmp\exp-l5-milestones\`).
- Pruned duplicate `checkpoints/exp_l5_grpo_v23_iter24_6k/latest.pt` (`2.32 GB` reclaimed).
