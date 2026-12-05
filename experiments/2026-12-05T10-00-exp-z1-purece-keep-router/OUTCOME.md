# Experiment Outcome: `EXP-Z1` — De-Confounded Pure-CE Keeping `InkTokenRouterV2` + `EXP-U05` KL-Lock

- **Verdict:** **`PROMOTE`** -> Locked into **`iter26_s2 -PureCE`** (Colab Slot 2 A100)!
- **Checkpoint Evaluated:** `D:\tmp\exp-z1-milestones\step_002000_ema.pt` (2,000 steps on `datasets/iter25_shards/`, Colab Slot 1 A100)
- **Measured Report:** `D:\tmp\uni-omr-suite31-ood\exp_z1_2k\report.json`

## Scientific Conclusion (De-Confounding `EXP-Z0 Arm B`)
In `EXP-Z0`, Arm B stripped BOTH the auxiliary loss stack AND `InkTokenRouterV2` (`--no-dynamic-routing`), causing severe HW collapse (`HW11_valid` `0.4560 / 0.3664`, `63.6%` photo DecOK). `EXP-Z1` isolated the two factors by stripping the aux stack (`mtp=0`, `bd3=0`, `stroke_hog=0`, `sys_y=0`, `sys_count=0`, `staff_seg=0`, `cass=0`, `mixstyle=0`, `label_smoothing=0`) while **keeping `InkTokenRouterV2` (`dynamic_routing=True`, `max_keep_ratio=0.75`, default `saliency_loss`) AND `EXP-U05` KL-Lock (`0.25`)**.

Result: **`EXP-Z1 2k` beat `iter25_s2 2k` (full aux stack) on EVERY SINGLE `suite31_hw` slice**, lifted **`HW11_valid photo` by `+4.41 pp`** (`0.4270 -> 0.4711`), and achieved **`90/90 = 100.0% DecOK`** (`+18.2 pp` HW11 clean DecOK and `+9.1 pp` HW11 photo DecOK vs `iter25_s2 2k`)!

## Measured Apples-to-Apples `suite31_hw` (`90` Pages, Strict Note F1 & DecOK)

| Slice | `EXP-Z0 Arm B 2k` (`--no-dynamic-routing`) | `iter25_s2 2k` (Full Aux Stack) | **`EXP-Z1 2k` (Pure-CE + Router + KL-Lock)** | Δ vs `iter25_s2 2k` | Δ vs `EXP-Z0 Arm B` |
|---|---|---|---|---|---|
| **Printed Clean (`31p`)** | `0.9289` (`100.0%`) | `0.9355` (`100.0%`) | **`0.9428` (`100.0%`)** | **`+0.73 pp`** | **`+1.39 pp`** |
| **Printed Photo (`31p`)** | `0.9382` (`100.0%`) | `0.9322` (`100.0%`) | **`0.9350` (`100.0%`)** | **`+0.28 pp`** | `-0.32 pp` |
| **`HW11_valid` Clean (`11p`)** | `0.4560` (`90.9%`) | `0.5123` (`81.8%`) | **`0.5184` (`100.0%`)** | **`+0.61 pp`** (`+18.2 pp` DecOK) | **`+6.24 pp`** |
| **`HW11_valid` Photo (`11p`)** | `0.3664` (`63.6%`) | `0.4270` (`90.9%`) | **`0.4711` (`100.0%`)** | **`+4.41 pp`** (`+9.1 pp` DecOK) | **`+10.47 pp`** |
| **`HW14` Clean (`14p`)** | `0.3777` (`92.9%`) | `0.4225` (`85.7%`) | **`0.4267` (`100.0%`)** | **`+0.42 pp`** | **`+4.90 pp`** |
| **`HW14` Photo (`14p`)** | `0.3064` (`71.4%`) | `0.3561` (`92.9%`) | **`0.3888` (`100.0%`)** | **`+3.27 pp`** | **`+8.24 pp`** |
| **`All42_valid` Clean (`42p`)** | `0.8050` (`97.6%`) | `0.8246` (`95.2%`) | **`0.8317` (`100.0%`)** | **`+0.71 pp`** | **`+2.67 pp`** |
| **`All42_valid` Photo (`42p`)** | `0.7885` (`90.5%`) | `0.7999` (`97.6%`) | **`0.8135` (`100.0%`)** | **`+1.36 pp`** | **`+2.50 pp`** |
| **`All45` Clean / Photo (`90p`)** | `0.7574 / 0.7417` | `0.7759 / 0.7530` | **`0.7822 / 0.7651` (`90/90 = 100.0%`)** | **`+0.63 / +1.21 pp`** | **`+2.48 / +2.34 pp`** |

## Action Executed
- **PROMOTED** `EXP-Z1` recipe (`Pure-CE` + `InkTokenRouterV2` + `EXP-U05` KL-Lock `0.25`) into `experiments/2026-12-05T16-00-iter26-s2/{EXPERIMENT.md, launch_iter26_slot2.ps1}` (`-PureCE` default for `iter26_s2` on Colab Slot 2 A100).
