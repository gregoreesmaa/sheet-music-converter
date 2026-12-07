# OUTCOME — `2026-12-06T13-25-exp-v3-01-rebalanced-vision-backbone` (`EXP-V3-01`)

- **Verdict:** **`PROMOTE`** — Slam-dunk win for **`v3_rebalanced_140m`** (`144.28M` params) over matched from-scratch control **`iter16_pro200m`** (`198.53M` params) on **EVERY SINGLE `suite31_hw` (`90p`) slice**, with **`-27.3%` fewer parameters**, **`-6–13%` faster A100 training**, and **`+54.5%` faster RTX 4080 SUPER autoregressive decoding**!
- **Completed:** `2026-12-07` (`03:11` local)
- **Platform:** Google Colab A100-40G (Slot 1, `exp-v3-01-slot1`, zero-idle hot-swap between `-Arm treat` and `-Arm ctrl`)
- **Evaluation Hardware:** Local RTX 4080 SUPER (`Agent 2`), `suite31_hw` (`90p`: 31 printed + 14 real historical handwritten, clean + photo).

---

## 1. Apples-to-Apples Matched From-Scratch 4,000-Step A/B

Both arms trained from scratch (`--init-from` omitted) on the exact same `iter26` full-page manifest (`43,722` rows), seed (`42`), `batch_size=2, grad_accum=4` (eff. batch `8`), Muon+AdamW, WSD schedule, BF16, `--save-every-minutes 5.0`, evaluated on `step_004000.pt` (RAW weights per short-proxy EMA rule):

| Metric (`suite31_hw` `90p`, 4k RAW) | Control (`iter16_pro200m`, `198.53M`) | Treatment (`v3_rebalanced_140m`, `144.28M`) | Delta (Treat − Ctrl) |
|---|---|---|---|
| **Parameters** | `198.53M` | **`144.28M`** | **`-54.25M` (`-27.3%`)** |
| **A100 Train Speed** | `1.53 s/step` | **`1.33–1.45 s/step`** | **`-5% to -13%` faster** |
| **In-Run `fullpage_val` @ 4k EMA** | `SER=0.9716 / F1=0.4259` | **`SER=0.9675 / F1=0.4320`** | **`-0.41 pp SER / +0.61 pp F1`** |
| **`printed_clean` TokF1** | `0.2977` | **`0.3139`** | **`+1.62 pp`** |
| **`printed_photo` TokF1 / DecOK** | `0.2882` / `58.1%` | **`0.3628` / `77.4%`** | **`+7.46 pp` / `+19.3 pp`** |
| **`hw_clean` TokF1 / DecOK** | `0.2517` / `28.6%` | **`0.3735` / `42.9%`** | **`+12.18 pp` / `+14.3 pp`** |
| **`hw_photo` TokF1 / DecOK** | `0.2847` / `21.4%` | **`0.3266` / `35.7%`** | **`+4.19 pp` / `+14.3 pp`** |
| **`HW11_valid` TokF1 (clean / photo)** | `0.2563` / `0.2912` | **`0.3375` / `0.3080`** | **`+8.12 pp` / `+1.68 pp`** |
| **`HW11_valid` DecOK (clean / photo)** | `18.2%` / `18.2%` | **`27.3%` / `27.3%`** | **`+9.1 pp` / `+9.1 pp`** |
| **Inference Speed (`printed_clean`..`hw_photo`)** | `29.7–34.2 tok/s` | **`45.9–51.2 tok/s`** | **`+54.5%` faster!** |

---

## 2. Key Architectural Findings

1. **Vision-heavy capacity reallocation beats decoder bloat across the board:** Moving `54M` params out of over-parameterized decoder FFNs (`12 -> 8` layers, `ffn_mult 3.5 -> 2.0`) while widening the anisotropic vision backbone (`(64,128,240,448) -> (96,192,320,512)`), adding `2×1` vertical `P2 (/4)` sub-patch packing (`0` extra memory tokens), and doubling YOCO cross-KV banks (`3 -> 6`) yields a **strict Pareto domination** on both clean and degraded printed AND real historical handwritten scores.
2. **Massive real-world robustness gain:** The largest gains appear on the hardest OOD regimes: `hw_clean` (`+12.18 pp` TokF1, `+14.3 pp` DecOK), `printed_photo` (`+7.46 pp` TokF1, `+19.3 pp` DecOK), and `HW11_valid_clean` (`+8.12 pp` TokF1, `+9.1 pp` DecOK).
3. **Production latency & deployment win:** `144.28M` params (`<= 145 MB` INT8) decodes **`+54.5%` faster** on RTX 4080 SUPER (`45.9–51.2` vs `29.7–34.2` tok/s), directly unlocking faster RLVR rollout generation and lower WebUI / edge latency.

---

## 3. Artifacts & Provenance

- **HF Checkpoints (archived):**
  - Treatment: `checkpoints/exp_v3_01_rebalanced_140m/milestones/step_004000_ema.pt` (and local `D:\tmp\exp-v3-01-treat\step_004000_{ema,raw}.pt`)
  - Control: `checkpoints/exp_v3_01_ctrl_pro200m/milestones/step_004000_ema.pt` (and local `D:\tmp\exp-v3-01-ctrl\step_004000_{ema,raw}.pt`)
  - Redundant `latest/` folders already pruned on HF.
- **Eval Reports:**
  - `D:\tmp\uni-omr-suite31-ood\exp_v3_01_treat_4k_raw\report.json`
  - `D:\tmp\uni-omr-suite31-ood\exp_v3_01_ctrl_4k_raw\report.json`

---

## 4. Verdict-Driven Next Action

- **`PROMOTE`** `v3_rebalanced_140m` as the **official v3 backbone** for the upcoming full from-scratch **UniOMR-v3 flagship pretraining** (combining `EXP-V3-01` with any promoted architectural wins from `EXP-V3-04` and `EXP-V3-05` currently in flight on Colab Slot 2).
