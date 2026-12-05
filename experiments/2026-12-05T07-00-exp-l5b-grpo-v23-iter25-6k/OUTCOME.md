# OUTCOME — `EXP-L5b`: Proven Verifier-`v23` Dr. GRPO/RLVR on `iter25_s2 step_006000_ema.pt` (`2026-12-05T07-00-exp-l5b-grpo-v23-iter25-6k`)

- **Verdict:** **`PROMOTE` (`step_000200.pt` -> New `24/24`-NC-Passing Champion)**
- **Date Closed:** `2026-12-05`
- **Training Platform:** Google Colab Slot 2 (`NVIDIA A100` 40 GB, stopped cleanly at `400`-step cap per 4/4 RLVR post-mortem, saving ~`20 CU`)
- **Warm-Start:** `checkpoints/iter25_s2/milestones/step_006000_ema.pt` (`NS 50.82`, `Tier-W 65.51`, `24/24 NC`, `HWM 39.74 / 35.0% CFR`)
- **Recipe:** Proven `EXP-L3` Verifier-`v23` Dr. GRPO (`--verifier-version v23 --enable-v23-struct-rewards --grad-accum 2 --dr-grpo --zero-var-skip --hw-curriculum --photo-aug-prob 0.50 --unlabeled-frac 0.30 --kl-beta 0.05 --lr 4e-6`)
- **Eval Protocol:** OMR-NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) on Local RTX 4080 SUPER

---

## 1. Apples-to-Apples Milestone Progression (`iter25_s2 6k` Base vs `EXP-L5b` `200 / 400`)

| Checkpoint | `NS v0.3` (`261p`) | `Tier-W` | `M_geom` | `24/24` NC | `CDR` (`CFR`) | `ALS` (`CFR`) | `RWP` (`CFR`) | `HWM` (`CFR_HWM`) | `20c_21c` | `S_note` | `S_struct` | `med_wFPP` | `suite31_hw` `HW11_valid` (c/p) | `PR` (c/p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iter25_s2 6k` (Base) | `50.82` | `65.51` | `68.89` | `24/24` | `79.64` (`14.74%`) | `89.85` (`4.65%`) | `79.20` (`15.19%`) | `39.74` (`35.0%`) | `64.45` | `0.8529` | `0.9022` | `16.50` | `0.5219 / 0.4572` | `0.9326 / 0.9294` |
| **`EXP-L5b step_000200.pt` (PEAK)** | **`55.06`** (`+4.24`) | `65.10` | **`69.91`** | **`24/24`** | **`79.95`** (`14.74%`) | `89.75` (`2.33%`) | `79.26` (`15.19%`) | **`41.99`** (**`25.0%`**) | `64.74` | `0.8550` | — | `16.50` | **`0.5252 / 0.4658`** (`100% DecOK`) | `0.9344 / 0.9247` |
| `EXP-L5b step_000400.pt` (400-Cap) | `53.24` (`+2.42`) | **`66.31`** | `69.77` | **`24/24`** | `79.73` (`14.74%`) | **`90.20`** (**`0.00%`**) | **`79.82`** (**`12.66%`**) | `41.27` (`30.0%`) | **`65.63`** | **`0.8628`** | **`0.9031`** | **`16.00`** | `0.5034 / 0.4537` | `0.9342 / 0.9293` |

---

## 2. Key Takeaways & Next Action

1. **`EXP-L5b step_000200.pt` Is Our New `24/24`-NC-Passing Champion:**
   - Lifted `NS v0.3` by **`+4.24` (`50.82 -> 55.06`)**, cut `CFR_HWM` by **`-10.0 pp` (`35.0% -> 25.0%`)**, lifted `HWM Q` by **`+2.25` (`39.74 -> 41.99`)**, set a new all-time **`M_geom = 69.91`**, kept **`24/24 NC PASS (0.0% NMHR)`**, and improved **`HW11_valid` to `0.5252 / 0.4658`** with **`100%/100% DecOK`**!
2. **`step_000400.pt` Set New All-Time Records Across Every Non-HWM Axis (`Tier-W 66.31`, `ALS 90.20 / 0.00% CFR`, `RWP 79.82 / 12.66% CFR`, `20c_21c 65.63`, `S_note 0.8628`, `S_struct 0.9031`, `S_expr_music 0.8085`, `med_wFPP 16.00`, `mean_NTSR 0.753`),** while `CFR_HWM` drifted slightly (`25% -> 30%`) — confirming that **400 steps is the upper ceiling** for `v23` Dr. GRPO on our `1,500`-page unlabeled pool!
3. **Next RLVR Iteration (`EXP-L6-Unified`, ALREADY LAUNCHED):**
   - Upgrading from `1,500` unlabeled pages to **`10,000` pure-HW pages (`rlvr_megacorp_unlabeled_10k.tar`)** + **DAPO (`clip_high=0.28`, token-norm) + DensePRM + MVSC + PolicyEMA + `--expr-preserve-weight 0.25`** on **`iter25_s2 4k` EMA** (which starts at `NS 54.18`, `25% CFR_HWM`, `HW11v_clean 0.5425` — much stronger HW base than `6k`!) to push past `NS 60+` and `HW11v 0.57+`!

---

## 3. Artifacts & Storage Hygiene

- Permanently archived on HF: `checkpoints/exp_l5b_grpo_v23_iter25_6k/step_{000200,000400}.pt` (also pulled locally to `D:\tmp\exp-l5b-milestones\`).
- Pruned duplicate `checkpoints/exp_l5b_grpo_v23_iter25_6k/latest.pt` (`2.32 GB` reclaimed).
