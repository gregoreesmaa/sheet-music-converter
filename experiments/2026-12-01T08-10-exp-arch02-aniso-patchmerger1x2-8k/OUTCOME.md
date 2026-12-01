# OUTCOME — `2026-12-01T08-10-exp-arch02-aniso-patchmerger1x2-8k` (`EXP-ARCH-02`)

**Verdict: `PROMOTE`** — Shattered the all-time handwritten `suite31_hw` Strict Note F1 record (**`0.3406` HW clean / `0.2798` HW photo**, **`100.0%` HW clean DecOK**, **`0.7445 / 0.7409` All-45**) and set an all-time NorthStar v0.2 **RWP `87.235`** (`NC 4/4 PASS`, `0.0% NMHR`). Promoted directly as the warm-start base for flagship `iter17a_s2` (`experiments/2026-12-01T15-05-iter17a-aniso1x2-sysy-16k/`).

## 1. Run Summary

- **Architecture change:** Anisotropic `PatchMerger1x2` (`--aniso-patch-merger`, `/8×/16` spatial stride — 2× vertical resolution for tight handwritten staves/ledger lines) with zero-shock `2x2 -> 1x2` weight projection.
- **HF Checkpoints:** `checkpoints/exp_arch02_aniso1x2/latest/uni_omr_v2_ema_latest.pt` (step `7,253` EMA).
- **Local Eval Reports:**
  - `D:\tmp\uni-omr-suite31-ood\exp_arch02_aniso1x2_step2220_ema_1536.json`
  - `D:\tmp\uni-omr-suite31-ood\exp_arch02_aniso1x2_step4224_fsa_1536.json`
  - `D:\tmp\uni-omr-suite31-ood\exp_arch02_aniso1x2_step7253_fsa_1536.json`
  - `D:\tmp\eval-northstar-exp_arch02_4448\report.json`

## 2. `suite31_hw` Progression (`1536px` EMA, 45 pieces / 90 pages)

| Step | PR Clean F1 (DecOK) | PR Photo F1 (DecOK) | HW Clean F1 (TokF1 / TokLCS / DecOK) | HW Photo F1 (TokF1 / TokLCS / DecOK) | All-45 Clean / Photo F1 | Speed (`tok/s`) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2,220** | `0.9189` (`93.6%`) | `0.9232` (`96.8%`) | `0.1610` (`0.7774` / `0.3916` / `57.1%`) | `0.1087` (`0.7516` / `0.3490` / `50.0%`) | `0.6831` / `0.6698` | `40.4` |
| **4,224** | **`0.9507`** (`100.0%`) | **`0.9514`** (`100.0%`) | `0.2852` (`0.7650` / `0.3813` / `85.7%`) | `0.2591` (`0.7627` / `0.3287` / `85.7%`) | `0.7437` / `0.7360` | `113.9` |
| **7,253** | `0.9269` (`96.8%`) | `0.9492` (`100.0%`) | **`0.3406`** (**`0.8125`** / **`0.4575`** / **`100.0%`**) | **`0.2798`** (**`0.7842`** / **`0.3975`** / `85.7%`) | **`0.7445`** / **`0.7409`** | `129.2` |

*Key trajectory:* After an expected initial re-adaptation dip at `2.2k` (`0.1610` HW) as the decoder adapted to 2× vertical `/8` tokens, `PatchMerger1x2` crossed `0.2852` HW + `0.9507 / 0.9514` PR at `4.2k`, and surged to **`0.3406` HW clean / `0.2798` HW photo** (`+7.6 pp` over Iter 14 `v2a` `0.265`, `+13.2 pp` over Iter 15 64k `0.209`) with **`100%` HW clean DecOK** (`14/14` valid decodes) and `tok_lcs=0.4575` at `7.25k`.

## 3. OMR-NorthStar v0.2 (`step 4,448` EMA)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **NC Gate** | **`4/4 PASS`** | `nc_fp=0`, `NMHR=0.0%` |
| **NorthStar Score (`NS`)** | `32.22` | 95% CI `[24.48, 40.88]`; `tier_weighted_ns=53.16`, `m_geom=62.78` |
| **RWP (Real-World Photos)** | **`87.235`** | All-time high (`CFR=0.0323`) |
| **CDR (Clean Digital)** | `86.494` | `CFR=0.0645` |
| **ALS (Archival / Low-Res)** | `85.967` | `CFR=0.0323` |
| **HWM (Handwritten)** | `23.947` | Measured at `4.4k` (prior to the `+5.5 pp` HW surge from `4.2k -> 7.25k`) |
| **Axes Macro** | `note=0.7612`, `struct=0.8479`, `expr=0.5488`, `play=0.7587` | `median_wfpp=64.0`, `mean_ntsr=0.6333`, `nupr=0.1983` |

## 4. Caveats & Action Taken

1. **Printed Clean dip at `7,253` (`0.9507 -> 0.9269`):** Driven by `1/31` truncated printed page (`no_eos_count=1`, `rest_bar_excess_total=1`); PR Photo held `0.9492` (`100%` DecOK). In `iter17a_s2`, we lower the fine-tuning LR (`muon_lr=0.0002`, `lr=0.00015`, WSD decay `25%`) and enforce a `4k` STOP gate at `PR clean >= 0.94` and `DecOK >= 98%`.
2. **VRAM safety with `PatchMerger1x2`:** `iter_recipe.py` now automatically halves `batch_size` (`4->2` on Colab A100, `8->4` on Colab H100) and doubles `grad_accum` whenever `--aniso-patch-merger` is enabled to keep `eff_bs=16` OOM-safe.
3. **Next Step (`PROMOTE`):** Launched `iter17a_s2` (`experiments/2026-12-01T15-05-iter17a-aniso1x2-sysy-16k/`) stacking `PatchMerger1x2` (`step 7,253` EMA warm-start) + `SysYHead` (`--use-sys-y-aux --sys-y-loss-weight 0.25`) + `--struct-token-loss-weight 3.0` for `16,000` steps on Colab Slot 1/2.
