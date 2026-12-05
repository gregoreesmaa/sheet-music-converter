# OUTCOME — `EXP-Z1`: De-Confounded Pure-CE + KEEP `InkTokenRouterV2` + KEEP `EXP-U05` KL-Lock (`2026-12-05T10-00-exp-z1-purece-keep-router`)

- **Verdict:** **`PROMOTE` -> Adopted as `iter26_s2` `-PureCE` Flagship Recipe**
- **Date Closed:** `2026-12-05`
- **Training Platform:** Google Colab Slot 1 (`NVIDIA A100` 40 GB, hot-swapped zero-wait from `EXP-L5`, `2,000` steps from `iter25_s2 step_002000_ema.pt`, `~0.33 steps/s` = `~15%` faster than full kitchen-sink, `~12 CU`)
- **Dataset:** `datasets/iter25_shards/` (`25,453` strict `VARIANCE.md v4` rows, matched 1-to-1 with `iter25_s2`)
- **Recipe Tested:**
  - **KEPT:** `InkTokenRouterV2` (`dynamic-routing=true`, `saliency-loss-weight=0.10`), `EXP-U05` KL-Lock (`pseudo-struct-rkl-weight=0.25, temp=1.0`), `text-aux-loss-weight=0.25`.
  - **STRIPPED:** `mtp`, `bd3`, `stroke_hog`, `sys_y`, `sys_count`, `staff_seg`, `label_smoothing`, `cass`, `mixstyle`; set `state=expr=struct=1.0`.
- **Eval Protocol:** `suite31_hw` (`90p`, clean + photo) on Local RTX 4080 SUPER (fast gate to unlock `iter26_s2`).

---

## 1. Apples-to-Apples Results (`suite31_hw` `90p` vs `iter25_s2 2k` & `EXP-Z0` Arm B)

| Model | `PR` (clean / photo) | `HW14` (clean / photo) | `HW11_valid` (clean / photo) | `DecOK` (`90p`) | Train Speed | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `EXP-Z0` Arm B (Pure-CE, `--no-dynamic-routing`) | — | — | `0.4560 / 0.3664` | — | `4–5×` slower decode | `DISCARD` |
| `iter25_s2 2k` (Full kitchen-sink) | `0.9355 / 0.9322` | `0.4225 / 0.3561` | `0.5123 / 0.4270` | `81.8% / 90.9%` HW | `0.294 steps/s` | Baseline |
| **`EXP-Z1 2k` (Pure-CE + KEEP Router + KL-Lock)** | **`0.9428 / 0.9350`** (`+0.73 / +0.28 pp`) | **`0.4267 / 0.3888`** (`+0.42 / +3.27 pp`) | **`0.5184 / 0.4711`** (**`+0.61 / +4.41 pp`!**) | **`90/90 = 100.0%`** (**`+18.2 / +9.1 pp`!**) | **`0.33 steps/s`** (`+15%` faster) | **`PROMOTE`** |

---

## 2. Scientific Conclusions & Action Taken

1. **De-Confounded `EXP-Z0` Arm B Completely:**
   - `EXP-Z0` Arm B's `-6.10 NS` collapse was caused by disabling `InkTokenRouterV2` dynamic routing (`--no-dynamic-routing`) + `EXP-U05` KL-Lock, **NOT** by removing `mtp`, `bd3`, `stroke_hog`, `sys_y`, `sys_count`, `staff_seg`, `cass`, `mixstyle`, or `label_smoothing`.
   - When `InkTokenRouterV2` + `EXP-U05` KL-Lock are kept and all 9 dead auxiliary losses/regularizers are stripped, `EXP-Z1` **beat `iter25_s2 2k` on EVERY SINGLE `suite31_hw` slice**, jumped **`+4.41 pp`** on `HW11_valid_photo` (`0.4711`, #2 all-time photo score at just 2k SFT!), achieved **`90/90 = 100.0% DecOK`** (zero truncations!), AND trained **`~15%` faster**.
2. **Immediate Promotion:**
   - Promoted to **`iter26_s2`** (`experiments/2026-12-05T16-00-iter26-s2/launch_iter26_slot2.ps1 -PureCE -ReuseExistingSession`, commit `750f9d5` + `c3045e0`) on `43,722` strict `VARIANCE.md v4` rows (`iter25` + `iter26_delta` shards) with `v11_iter26` stratification + `text-aux=0.75` + `expr=1.5`!
3. **Artifacts:** Archived at HF `checkpoints/exp_z1_purece_keep_router/milestones/step_002000_ema.pt` and local `D:\tmp\exp-z1-milestones\step_002000_ema.pt`.
