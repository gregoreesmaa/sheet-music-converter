# OUTCOME — `EXP-L5` (`v23` Dr. GRPO RLVR on `iter24_s2 6k` EMA, `400`-Step Cap)

- **Date:** 2026-12-05
- **Base Checkpoint:** `iter24_s2 step_006000_ema.pt` (NorthStar v0.3 `NS = 51.26`, `Tier-W = 55.48`, `M_geom = 67.42`, `HWM = 38.96 / 30.0% CFR`, `24/24` NC PASS; `suite31_hw` `PR 0.9347/0.9296`, `HW11_valid 0.5116/0.4380`)
- **Algorithm:** Proven `v23` Dr. GRPO sequence-level RLVR (`400`-step cap, replacing discarded `EXP-L4` `v24_clean`) on Colab Slot 1 A100
- **Verdict:** **`PROMOTE step_000400` over `iter24_s2 6k` base** (`NS v0.3 = 53.79 [+2.53 vs base, +2.51 vs step 200]`, `Tier-W = 61.72 [+6.24]`, `24/24 NC PASS`, `ALS 0.00% CFR`, `HWM 40.65 / 25.0% CFR [-5.0 pp]`, `20c_21c = 63.43 / 25.0% CFR` all-time low; **superseded as overall champion by `EXP-L5b step_000200` `NS 55.06` & WebUI default `EXP-L3 step_000400` `NS 55.77`**).

---

## 1. Apples-to-Apples NorthStar v0.3 (`261p`, `24/24` NC Gate)

Artifacts:
- `D:\tmp\northstar-eval-runs-v0.3\exp_l5_200\report.json`
- `D:\tmp\northstar-eval-runs-v0.3\exp_l5_400\report.json`

| Metric | `iter24_s2 6k` Base | `EXP-L4` (`v24_clean`, `50`) | `EXP-L5 step 200` | `EXP-L5 step 400` (`PROMOTE`) |
|---|---:|---:|---:|---:|
| **NorthStar `NS`** | `51.26` | `45.35 (-5.91)` | `51.28 (+0.02)` | **`53.79 (+2.53)`** |
| **NC Gate (`24/24`)** | `24/24 PASS (0.0%)` | `24/24 PASS` | **`24/24 PASS (0.0%)`** | **`24/24 PASS (0.0%)`** |
| **`M_geom`** | `67.42` | — | `67.66` | **`68.41 (+0.99)`** |
| **`Tier-W`** | `55.48` | — | `60.26 (+4.78)` | **`61.72 (+6.24)`** |
| **`CDR` (CFR)** | `77.40 (18.95%)` | — | `78.85 (16.84%)` | **`78.99 (14.74%)`** |
| **`ALS` (CFR)** | `89.73 (2.33%)` | `(11.63%)` | **`89.34 (0.00%)`** | **`88.63 (0.00%)`** |
| **`RWP` (CFR)** | `76.39 (15.19%)` | — | **`77.56 (12.66%)`** | `76.96 (12.66%)` |
| **`HWM` (CFR)** | `38.96 (30.0%)` | `(45.0%)` | `38.35 (30.0%)` | **`40.65 (25.0%, -5.0 pp)`** |
| **`S_note` / `S_struct`** | `0.8391 / 0.8879` | — | `0.8491 / 0.8988` | **`0.8489 / 0.8973`** |
| **`S_expr_music` / `text_ne`** | `0.78 / 0.05` | — | `0.7780 / 0.0295` | `0.7805 / 0.0298` |
| **`median_wFPP` / `NUPR`** | `— / 11.8%` | — | `18.0 / 11.39%` | **`18.0 / 10.13%`** |
| **`20c_21c` (CFR)** | `61.47` | — | — | **`63.43 (25.0% CFR — REC LOW)`** |

---

## 2. Apples-to-Apples `suite31_hw` (`90p`: 31 Printed + 14 Real HW, Clean & Photo)

Artifacts:
- `D:\tmp\uni-omr-suite31-ood\exp_l5_200\report.json`
- `D:\tmp\uni-omr-suite31-ood\exp_l5_400\report.json`

| Slice (Clean / Photo) | `iter24_s2 6k` Base | `EXP-L5 step 200` | `EXP-L5 step 400` (`PROMOTE`) |
|---|---:|---:|---:|
| **`printed_31` Note F1** | `0.9347 / 0.9296` | `0.9399 / 0.9304` (`100%/100%` DecOK) | **`0.9385 / 0.9363` (`100%/100%` DecOK)** |
| **`hw11_valid` Note F1** | `0.5116 / 0.4380` | `0.4892 / 0.4147` | **`0.5170 / 0.4330`** |
| **`hw14` Note F1** | `0.4229 / 0.3628` | `0.4034 / 0.3444` | **`0.4261 / 0.3604`** |
| **`all42_valid` Note F1** | `0.8239 / 0.8009` | `0.8219 / 0.7953` | **`0.8281 / 0.8045`** |
| **`all45` Note F1** | `0.7755 / 0.7533` | `0.7730 / 0.7481` | **`0.7791 / 0.7572`** |

---

## 3. Key Takeaways

1. **Decisive Recovery vs `EXP-L4` (`+8.44 NS`):** Switching back from `v24_clean` (`NS 45.35`) to proven `v23` anti-collapse guards lifted `iter24_s2 6k` cleanly to **`NS 53.79` (`+2.53`)** and **`Tier-W 61.72` (`+6.24`)** at step `400` with **`0.0%` NMHR (`24/24 NC PASS`)** and **`0.00%` ALS CFR**.
2. **Reinforces the `400`-Step RLVR Cap & `EXP-L6-Unified` Direction:** `EXP-L5` peaked at step `400` (`51.28 -> 53.79`) and freed Slot 1 cleanly for `EXP-Z1` (`PROMOTE`) and now `EXP-L6-Unified` (`DAPO + DensePRM + MVSC + --expr-preserve-weight 0.25`).
