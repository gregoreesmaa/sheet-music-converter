# OUTCOME — `2026-12-01T08-10-exp-arch03-sysy-bandgate` (`EXP-ARCH-03`)

**Verdict: `PROMOTE`** — Reactivating the dead `SysYHead` vertical system-center auxiliary head (`--use-sys-y-aux --sys-y-loss-weight 0.25`, 0% inference overhead) on the isotropic `/16` baseline delivered monotonic `2k -> 4k -> 8k` gains and set new all-time **`suite31_hw` Printed Clean (`0.9561`, `100.0%` DecOK) and All-45 Clean (`0.7567`, `100.0%` DecOK)** records, while lifting HW clean to **`0.3151`** (`100.0%` DecOK, `0` truncations, `rest_bar_excess` down `25 -> 20`) and HW photo to **`0.2515`**. Already promoted and integrated alongside `PatchMerger1x2` (`EXP-ARCH-02`) into flagship **`iter17a_s2`** (`experiments/2026-12-01T15-05-iter17a-aniso1x2-sysy-16k/`) and **`iter18_s2`** (`experiments/2026-12-01T19-45-iter18-hw85-d2d3-allcent-16k/`).

## 1. Run Summary

- **Architecture / Loss Change:** Reactivated `SysYHead` (`--use-sys-y-aux --sys-y-loss-weight 0.25`) on the `/16` isotropic `PatchMerger2x2` baseline (`0` extra inference parameters/FLOPs), trained `8,000 / 8,000` steps (`train rc=0`) on Colab Slot 2.
- **HF Checkpoints:** `gregoreesmaa/sheet-music-converter-omr` → `checkpoints/exp_arch03_sysy/milestones/step_008000_ema.pt` (also `step_004000_ema.pt`, `latest/uni_omr_v2_ema_latest.pt`).
- **Local Eval Reports (`suite31_hw`, 45 pieces / 90 pages, `1536px`, `--use-grammar --use-mtp-spec --bf16 --no-cudnn --max-len 3584`):**
  - `D:\tmp\uni-omr-suite31-ood\exp_arch03_sysy_step2000_fsa_1536.json`
  - `D:\tmp\uni-omr-suite31-ood\exp_arch03_sysy_step4000_fsa_1536.json`
  - `D:\tmp\wave21_evals\exp_arch03_8000\suite31_hw_8000.json`
  - *(NorthStar v0.2 intentionally skipped on standalone `EXP-ARCH-03` 8k because `SysYHead` is already promoted into `iter17a_s2` and `iter18_s2`, keeping local RTX 4080S free for Noisy-Student v3.1.)*

## 2. `suite31_hw` Progression (`1536px` EMA, 45 pieces / 90 pages)

| Step | PR Clean F1 (DecOK) | PR Photo F1 (DecOK) | HW Clean F1 (TokF1 / TokLCS / DecOK / RBE) | HW Photo F1 (TokF1 / TokLCS / DecOK / RBE) | All-45 Clean / Photo F1 | Speed (`tok/s`) |
| ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2,000** | `0.9465` (`100.0%`) | `0.9453` (`100.0%`) | `0.2912` (`0.7926` / `0.4177` / `92.9%` / `22`) | `0.2386` (`0.7548` / `0.3501` / `85.7%` / `34`) | `0.7426` / `0.7254` | `105.6` |
| **4,000** | `0.9497` (`100.0%`) | `0.9481` (`100.0%`) | `0.3086` (`0.7976` / `0.4050` / `92.9%` / `25`) | `0.2446` (`0.7815` / `0.3505` / `92.9%` / `29`) | `0.7503` / `0.7292` | `118.3` |
| **8,000 (Final)** | **`0.9561`** (`100.0%`) | **`0.9481`** (`100.0%`) | **`0.3151`** (**`0.8011`** / `0.3962` / **`100.0%`** / **`20`**) | **`0.2515`** (**`0.7873`** / `0.3257` / `92.9%` / **`22`**) | **`0.7567`** / **`0.7314`** | `86.7` |
| **`4k → 8k` Δ** | **`+0.64 pp`** | `+0.00 pp` | **`+0.65 pp`** (`+7.1 pp` DecOK, `-5` RBE) | **`+0.69 pp`** (`-7` RBE) | **`+0.64 pp`** / **`+0.22 pp`** | — |

### Key Takeaways

1. **Zero-cost vertical grounding lifts every split monotonically (`2k → 4k → 8k`):** Even on the legacy `/16` isotropic `PatchMerger2x2` backbone, reactivating `SysYHead` pushed Printed Clean to **`0.9561`** (`+0.24 pp` over Iter 16b 24k `0.9537`), All-45 Clean to **`0.7567`** (`100.0%` DecOK across all `45/45` clean pages, `0` truncations, `0` no-EOS), and HW Clean to **`0.3151`** (`+2.33 pp` over Iter 16b best `0.2918`, with `100.0%` HW clean DecOK and `rest_bar_excess` dropping `25 → 20` clean / `29 → 22` photo).
2. **Orthogonal to `PatchMerger1x2` (`EXP-ARCH-02`):** While `PatchMerger1x2` (`/8×/16`) delivered the larger HW vertical-resolution leap (`0.3406` HW clean / `0.2798` HW photo), `SysYHead` independently stabilized full-page system structure (`100%` clean DecOK, `0.9561` PR clean) with zero inference latency/VRAM penalty.
3. **Standout HW pieces at `8k`:** `hw-beethoven-das-blumchen-wunderhold-d-b` (`0.825 / 0.828`), `hw-cornelius-botschaft-d-b` (`0.699 / 0.611`), `hw-debussy-la-plus-que-lente` (`0.502 / 0.483`), `hw-debussy-berceuse-heroique` (`0.466 / 0.373`).

## 3. Action Taken (`PROMOTE`)

- **`SysYHead` (`--use-sys-y-aux --sys-y-loss-weight 0.25`) is already promoted** into:
  - **`iter17a_s2`** (`experiments/2026-12-01T15-05-iter17a-aniso1x2-sysy-16k/`) — combining `PatchMerger1x2` + `SysYHead` + `struct=3.0` (`4k` EMA already reached `HWM=28.73`, `TierW=61.17`, `all45=0.7538`, `hw=0.3166/0.2712`).
  - **`iter18_s2`** (`experiments/2026-12-01T19-45-iter18-hw85-d2d3-allcent-16k/`) — launched on Colab Slot 2 with `v6_hw85` (`85%` HW) + `EXP-D2` `v0.10.0` + `4,096` All-Centuries real-HW style pool.
