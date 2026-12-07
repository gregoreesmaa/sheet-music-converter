# OUTCOME — `2026-12-07T04-45-exp-l6c-rlvr-next-iter27-6k` (`EXP-L6c`)

- **Verdict:** **`DISCARD`** — Post-WSD `RLVR-Next` (`200_ema` & `400_ema`) on top of the already-cooled **`iter27_s2 step_006000_ema.pt`** champion (`NS v0.3 = 59.88`, `15.0%` HWM CFR, `100%` DecOK) regressed NorthStar v0.3 (`-1.71` at `200`, `-1.77` at `400`), bumped `HWM CFR` back up `+5.00 pp` (`15.0% -> 20.0%`), added `3` truncations (`0 -> 3`), and regressed `suite31_hw` `HW11_dok` (`100% -> 81.8%`).
- **Completed:** `2026-12-07`
- **Base Checkpoint:** `iter27_s2 step_006000_ema.pt` (`NS v0.3 = 59.88`, `HWM = 46.46 / 15.00% CFR`, `HW11_valid = 0.5792 / 0.4937`, `90/90 = 100.0%` DecOK)
- **Evaluation Hardware:** Local RTX 4080 SUPER (`Agent 2`), **OMR-NorthStar v0.3 (`261p`, `24/24` NC)** + **`suite31_hw` (`90p`)**.

---

## 1. Apples-to-Apples Results (`NorthStar v0.3` `261p` & `suite31_hw` `90p`)

| Metric | `iter27_s2 6k` Base (CHAMP) | `EXP-L6c 200_ema` | **`EXP-L6c 400_ema` (FINAL)** | Delta (`400` vs Base) |
|---|---:|---:|---:|---:|
| **NorthStar v0.3 Composite `NS`** | **`59.88`** | `58.17` (`-1.71`) | **`58.11`** (`95% CI [48.65, 64.24]`) | **`-1.77`** |
| **`M_geom`** | **`71.19`** | — | `70.84` | `-0.35` |
| **`Tier-W`** | `65.26` | `65.84` | **`65.86`** | `+0.60` |
| **`CDR` Q / CFR** | `78.13` / `15.79%` | — | **`78.66`** / `13.68%` | `+0.53` / `-2.11 pp` |
| **`ALS` Q / CFR** | **`90.09`** / `0.00%` | — | `89.61` / `0.00%` | `-0.48` / `0.00 pp` |
| **`RWP` Q / CFR** | **`78.56`** / `13.92%` | — | `78.06` / `13.92%` | `-0.50` / `0.00 pp` |
| **`HWM` Q / CFR** | **`46.46`** / **`15.00%`** | — | `45.76` / `20.00%` | `-0.70` / **`+5.00 pp`** |
| **`S_note` / `S_struct` / `S_expr`** | `— / — / 0.6091` | — | `0.8462 / 0.8940 / 0.6037` | `S_expr -0.0054` |
| **`median_wFPP` / `P90` / `NUPR`** | `— / 573.70 / —` | — | `19.00 / 566.30 / 8.9%` | `P90 -7.40` |
| **`24/24 NC` / `trunc` / `py_fallback`** | **`24/24` / `0` / `0`** | `24/24` | `24/24` / **`3`** / `0` | `+3` trunc |
| **`suite31_hw` `PR` (clean / photo)** | **`0.9428 / 0.9410`** | — | `0.9381 / 0.9370` | `-0.47 / -0.40 pp` |
| **`suite31_hw` `HW11_valid` (clean / photo)** | `0.5792 / 0.4937` (`100%` DecOK) | **`0.5805`** (clean record) | `0.5714 / 0.4843` (**`81.8%` `HW11_dok`**) | `-0.78 / -0.94 pp` |
| **`suite31_hw` `HW14` (clean / photo)** | **`0.4743 / 0.4062`** | — | `0.4681 / 0.3984` | `-0.62 / -0.78 pp` |

---

## 2. Root Cause & Strategic Takeaway

- **Post-WSD RLVR degrades an already-well-calibrated SFT champion:** Earlier RLVR wins (`EXP-L5c`, `EXP-L6b`) started from pre-cooldown `4k` checkpoints (`25%` HWM CFR) where high-variance failures left large RLVR headroom. Starting `EXP-L6c` on top of post-WSD `iter27_s2 6k` (already down to `15.0%` HWM CFR and `100%` DecOK) perturbed calibrated SFT token probabilities, introducing `3` truncations, `+5.00 pp` HWM CFR, and `-18.2 pp` `HW11_dok`.
- **Action:**
  1. **`DISCARD` `EXP-L6c`** — keep **`iter27_s2 step_006000_ema.pt`** (`NS 59.88`, `117.82 MB` `int4_sym_b64` live WebUI) as the undefeated champion and live default.
  2. Run **`iter28_s2`** as **Pure SFT + WSD Cooldown** (`v12_iter28` 100% exact-GT manifest, real visual `SysYHead` centroids `a26a9e4`, `0eded2c` legacy `hw_sim` poison pruner) rather than post-WSD RLVR.

---

## 3. Artifacts

- **NorthStar v0.3 Report (`400_ema`):** `D:\tmp\northstar-eval-runs-v0.3\exp_l6c_400_ema\report.json`
- **Checkpoints:** `D:\tmp\exp-l6c-milestones\` (`step_000200_ema.pt`, `step_000400_ema.pt`)
