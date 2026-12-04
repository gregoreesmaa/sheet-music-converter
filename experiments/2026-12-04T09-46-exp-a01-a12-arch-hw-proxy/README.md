# EXP-A01+A12 — Wave-A Architectural HW-Boost Proxy (2k Steps, Colab Slot 1)

- **Experiment ID:** `2026-12-04T09-46-exp-a01-a12-arch-hw-proxy`
- **Status:** `RUNNING` (Colab Slot 1 `exp-a01-a12-slot1`, strictly `H100 -> A100` ONLY)
- **Codebase Commit:** `42c1f6a` (plus this experiment scaffolding commit)
- **Warm-Start Checkpoint:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt`
- **Dataset:** `datasets/iter23/` (`18,362` pure `<staff-def>` `bekern-full` rows, `v9_iter23`, exact apples-to-apples comparator vs `iter23_s2`)
- **HF Checkpoint Target:** `checkpoints/exp_a01_a12_proxy/` (`step_002000_ema.pt`, `step_002000.pt`)
- **Budget:** `2,000` steps (~45–60 min on A100/H100, ~7–10 CU)

## Architecture Additions Under Test (`42c1f6a`)

1. **`EXP-A01` (`ColumnarStaffRectifier`, `+0.08M` params):**
   - `--enable-staff-rectifier --rectifier-max-disp 0.06 --rectifier-smooth-weight 0.05`
   - Zero-initialized columnar vertical warp rectifier to straighten wavy/bowed handwritten staves before cross-attention.
2. **`EXP-A12` (Vertical-Profile `StructureVerifyHead` + `EosProgressGate`, `+0.55M` params):**
   - `--enable-vprofile-struct-head --vprofile-struct-loss-weight 0.20`
   - Exact `0.0` step-0 logit diff (`16/16` CPU parity tests PASS), providing structural system/staff verification and progress-aware EOS gating.

## Evaluation Protocol (NorthStar v0.3 `261p` + `suite31_hw` `90p` ONLY)

Apples-to-apples comparison against `iter23_s2` milestones (same dataset `datasets/iter23/`, same `v9_iter23` recipe, same `step_002000_ema.pt` starting point):

| Comparator | NorthStar v0.3 `NS` | `HWM` | `20c_21c` | `suite31_hw` `HW11_valid` (clean / photo) |
|---|---|---|---|---|
| `iter23_s2 2k` (warm-start) | `52.47` | `40.38` | `53.76` | `0.5151 / 0.4510` |
| `iter23_s2 4k` (+2k baseline) | `49.03` | `38.96` | `54.24` | `0.5023 / 0.4186` |
| **`EXP-A01+A12 2k` (this run)** | *TBD* | *TBD* | *TBD* | *TBD* |

- **PROMOTE** into `iter24` flagship if `EXP-A01+A12 2k` clearly beats `iter23_s2 4k` on **NorthStar v0.3 `HWM` / `NS`** and **`suite31_hw` `HW11_valid`** without NC regression (`>= 22/24 NC PASS`).
