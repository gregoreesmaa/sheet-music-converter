# OUTCOME — `EXP-A13`: Phase-0 `1.0×` vs `1.5×` Horizontal Acuity Gate (`2026-12-05T10-05-exp-a13-horiz-stride8-acuity-gate`)

- **Verdict:** **`DISCARD` (`KILL_TRUE_DEAD_END`)** — Hard kill-gate triggered at **`0 CU`** (`delta_s_expr_text = +0.0123 < +0.05` AND `delta_hwm_q = +1.66 < +3.0`, plus `CFR_HWM` worsened `+5.0 pp` from `25.0% -> 30.0%` and `delta_hwm_photo` worsened from `-3.93 -> -11.66`).
- **Action:** Close `EXP-A13` permanently; do **NOT** refactor `pro200m` to `(8, 8)` horizontal stride or spend cloud CU on Phase-1 training. Keep `(16, 8)` anisotropic patch merger for `iter26+`.
- **Platform & Cost:** Local RTX 4080 SUPER (`--no-cudnn`, NCHW, BF16), `0 CU`, `23.0 min` wall-clock (`1,378.5 s` for 60 pages at `1.5×`, `60/60` Rust `assembly-serialize.exe`, `0` py-fallback, `0` trunc/no_eos).
- **Checkpoint Tested:** `iter25_s2 step_004000_ema.pt` (`D:\tmp\iter25-milestones\step_004000_ema.pt`), reusing 60/60 `1.0×` preds from `D:\tmp\northstar-eval-runs-v0.3\iter25_s2_4k\preds`.
- **Slice:** Stratified 60-page text-bearing + full HWM slice (`20 HWM`, `15 CDR`, `15 RWP`, `10 ALS`).
- **Artifacts:** `D:\tmp\exp-a13-phase0-acuity-gate\phase0_verdict.json`, `scale_1.0x/report.json`, `scale_1.5x/report.json`.

---

## Measured Results (`1.0×` vs `1.5×` on 60-Page Acuity Slice)

| Metric | `scale_1.0x` (`1536/1280`, `max_mem=3072`) | `scale_1.5x` (`2304/1920`, `max_mem=6912`) | Delta (`1.5× - 1.0×`) | Kill-Gate Threshold | Pass? |
|---|---:|---:|---:|---:|---|
| **NS Score (60p slice)** | `51.31` | `51.68` | `+0.37` | — | — |
| `M_geom` / `Tier-W` | `65.27 / 50.50` | `66.84 / 51.14` | `+1.57 / +0.64` | — | — |
| **`S_expr_text`** | `0.0744` | `0.0867` | **`+0.0123`** | `>= +0.0500` | **FAIL** |
| `S_expr_text_nonempty` | `0.0424` | `0.0552` | `+0.0128` | — | — |
| **`HWM Q` (`n=20`)** | `41.01` | `42.67` | **`+1.66`** | `>= +3.00` | **FAIL** |
| **`CFR_HWM`** | `25.0%` | **`30.0%`** | **`+5.0 pp`** | `<= +5.0 pp` | Borderline |
| `delta_hwm_photo` | `-3.93` | **`-11.66`** | **`-7.73`** | — | Regressed |
| `CDR` (`n=15`) | `71.09 (26.7% CFR)` | `72.03 (26.7% CFR)` | `+0.95` | — | — |
| `ALS` (`n=10`) | `87.99 (0.0% CFR)` | `88.23 (0.0% CFR)` | `+0.24` | — | — |
| `RWP` (`n=15`) | `70.77 (20.0% CFR)` | `73.61 (26.7% CFR)` | `+2.84 (+6.7 pp CFR)` | — | — |
| `S_note` / `S_struct` / `S_expr_music` | `0.6824 / 0.8113 / 0.6502` | `0.7011 / 0.8220 / 0.6636` | `+0.019 / +0.011 / +0.013` | — | — |
| `median_wFPP` / `mean_NTSR` | `79.75 / 0.520` | `91.50 / 0.495` | `+11.75 / -0.025` | — | Regressed |
| `py_fallback` / `trunc` | `0 / 0` | `0 / 0` | `0` | `0` | PASS |

---

## Scientific Takeaways

1. **Horizontal pixel acuity is NOT the bottleneck for `S_expr_text` (`+0.0123`) or `HWM` (`+1.66`):** Giving the encoder `1.5×` linear resolution (`2.25×` pixels, `2.25×` memory tokens `k=12,230/31,968`) produced negligible text gain (`+0.0123`) and sub-threshold HWM lift (`+1.66 Q`) while **worsening** `CFR_HWM` (`25% -> 30%`), `RWP CFR` (`20.0% -> 26.7%`), `delta_hwm_photo` (`-3.93 -> -11.66`), `median_wFPP` (`79.75 -> 91.50`), and `mean_NTSR` (`0.520 -> 0.495`), at `~2.3×` decode latency (`23.0 s/page`).
2. **Closed at `0 CU`:** Directly rules out `(8, 8)` horizontal stride refactoring for `iter26`, preserving compute for high-ROI data scaling + `v23` Dr. GRPO / RLVR.
