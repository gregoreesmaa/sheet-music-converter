# OUTCOME — `2026-12-06T13-28-exp-v3-04-system-layout-cursor-band` (`EXP-V3-04`)

- **Verdict:** **`DISCARD`** — Regressed **`-1.80 NS`** vs its `iter26b_s2 4k` warm-start base (`52.37` vs `54.17`) and **`-2.80 NS`** vs `iter26b_s2 6k` (`55.17`), with **`HWM CFR` jumping `+10.0 pp`** (`25.0% -> 35.0%`), **`RWP delta_photo = -2.42`**, and **`bs=1` VRAM overhead** from `--soft-band-cross-attn`. Do NOT merge `SysStaffBarHead` / `VerticalConvSysCountHead` / `SoftBandCrossAttn` into UniOMR-v3!
- **Completed:** `2026-12-07` (`05:28` local)
- **Platform:** Google Colab Slot 2 A100-40G (`exp-v3-04-slot2`, `13bf916`, `bs=1, ga=16`, 3,000 steps warm-started from `checkpoints/iter26b_s2/milestones/step_004000_ema.pt`)
- **Evaluation Hardware:** Local RTX 4080 SUPER (`Agent 2`), **OMR-NorthStar v0.3 (`261p`, `24/24 NC`, `0` trunc, `0` py-fallback)** + **`suite31_hw` (`90p`)**.

---

## 1. Apples-to-Apples NorthStar v0.3 (`261p`) & `suite31_hw` (`90p`)

| Metric | `iter26b_s2 4k` Base | `iter26b_s2 6k` SFT | **`EXP-V3-04 3k` EMA** | Delta vs `4k` Base |
|---|---|---|---|---|
| **NorthStar v0.3 Composite `NS`** | `54.17` | `55.17` | **`52.37`** | **`-1.80`** |
| **`M_geom`** | `70.58` | — | **`70.15`** | `-0.43` |
| **`Tier-W`** | — | — | **`63.60`** | — |
| **`HWM` Q / CFR** | `43.16` / `25.0%` | `43.13` / `25.0%` | **`43.48` / `35.00%`** | **`+10.0 pp CFR` (worse)** |
| **`CDR` Q / CFR** | `80.12` | — | **`80.11` / `12.63%`** | `-0.01` |
| **`ALS` Q / CFR** | — | — | **`89.48` / `2.33%`** | — |
| **`RWP` Q / CFR (`delta_photo`)** | `80.07` | — | **`77.69` / `13.92%` (`-2.42`)** | **`-2.38`** |
| **`S_note` / `S_struct` / `S_expr`** | `— / — / 0.6103` | — | **`0.8476 / 0.8927 / 0.5989`** | `-0.0114 S_expr` |
| **`median_wFPP` / `NUPR` / `dropped_sys`** | — | — | **`16.50` / `9.3%` / `6.3%`** | — |
| **`24/24 NC` / `trunc` / `py_fallback`** | `24/24` / `0` / `0` | `24/24` / `0` / `0` | **`24/24` / `0` / `0`** | PASS |
| **`suite31_hw` `PR` (clean / photo)** | — | — | **`0.9450 / 0.9349`** (`100%/100%`) | — |
| **`suite31_hw` `HW11_valid` (clean / photo)** | `— / 0.4917` | — | **`0.5436 / 0.4859`** (`81.8%/90.9%`) | `-0.58 pp` photo |
| **`suite31_hw` `HW14` (clean / photo)** | — | — | **`0.4464 / 0.4001`** | — |
| **In-Run 3k EMA Val** | — | — | `fp SER=0.2674 F1=0.9219`, `hw SER=0.5107 F1=0.7243` | `composite_ser=0.3769` |

---

## 2. Root-Cause Diagnosis

1. **Soft-band cross-attention over-constrains real-world curved/skewed systems:** While in-run synthetic `fullpage_val` looked strong (`SER=0.2674`, `sys_exact=0.875`), on real-world OOD handwritten manuscripts (`HWM`) and phone photos (`RWP`), soft vertical band bias caused `HWM CFR` to jump `+10.0 pp` (`25% -> 35%`) and `RWP` to drop `-2.38` (`delta_photo = -2.42`).
2. **High VRAM & compute cost (`bs=1` forced on A100-40G):** Adding the per-query vertical band attention bias pushed `bs=2` `0.65 GB` over A100-40G VRAM, forcing `bs=1, ga=16` (`~30%` slower wall-clock) for negative OOD return.
3. **Training signal cleanly separated:** `EXP-V3-04` is a clean negative ablation — zero ambiguity.

---

## 3. Artifacts & Provenance

- **NorthStar v0.3 Report:** `D:\tmp\northstar-eval-runs-v0.3\exp_v3_04_3k_ema\report.json`
- **Suite31 HW Report:** `D:\tmp\uni-omr-suite31-ood\exp_v3_04_3k_ema\report.json`
- **Local Checkpoint:** `D:\tmp\exp-v3-04-milestones\step_003000_ema.pt` (`761.41 MB`)
- **HF Cleanup:** Redundant `latest/` and `step_001500_ema.pt` already pruned; `step_003000_ema.pt` pruned from HF on `DISCARD` to preserve `< 90 GB` headroom (local copy retained on `D:\tmp`).

---

## 4. Verdict-Driven Next Action

- **`DISCARD`** `EXP-V3-04`. Slot 2 A100 has already hot-swapped into **`EXP-V3-05`** (`+72`-param `--visual-gated-xattn`, `bs=2, ga=8`, ETA `~05:49`), followed immediately by **`EXP-V3-03`** (`rope_coord_scale_y=256` + `StaffGeometryField`, pre-staged at `dab261e`).
