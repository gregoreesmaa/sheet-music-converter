# PLAN — `EXP-A01+A12` Wave-A Architectural HW-Boost Proxy (`2,000` Steps)

## Hypothesis

Adding zero-initialized **`EXP-A01` (`ColumnarStaffRectifier`, `+0.08M`)** and **`EXP-A12` (`StructureVerifyHead` + `EosProgressGate`, `+0.55M`)** on top of `iter23_s2 step_002000_ema.pt` improves handwritten staff geometry handling, system/staff structural verification, and EOS calibration on **NorthStar v0.3 (`261p`)** (`HWM`, `NS`) and **`suite31_hw` (`90p`)** (`HW11_valid`) relative to the identical-data `+2,000`-step baseline (`iter23_s2 4k`: `NS v0.3 = 49.03`, `HWM = 38.96`, `HW11_valid = 0.5023 / 0.4186`).

## Exact Run Configuration

- **Hardware:** Colab Slot 1 (`exp-a01-a12-slot1`), strictly **`H100 -> A100` ONLY** (zero L4 fallback).
- **Warm-start:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (`--init-from`, fresh optimizer & WSD schedule over `2,000` steps).
- **Dataset:** `datasets/iter23/` (`18,362` pure `<staff-def>` `bekern-full` rows + `1,500` RISM style pool).
- **Recipe & Flags:** `iter20` `stage2` with:
  - `--stratified-preset v9_iter23`
  - `--require-bekern-full-gt`
  - `--text-aux-loss-weight 0.25`
  - `torch-compile=false` (no `--channels-last`; full Rounds 1–4 eager speed stack)
  - `--enable-staff-rectifier --rectifier-max-disp 0.06 --rectifier-smooth-weight 0.05`
  - `--enable-vprofile-struct-head --vprofile-struct-loss-weight 0.20`
  - `--steps 2000 --ema-milestone-steps 2000`
- **Mandatory Pre-Launch Gate:** Run 20-step perf gate on the provisioned H100/A100 VM before committing to `2,000` steps; abort immediately if `rc != 0` or NaN/OOM.
- **Checkpoints & Cleanup:** Upload `step_002000_ema.pt` and `step_002000.pt` to `checkpoints/exp_a01_a12_proxy/` on HF, then terminate `exp-a01-a12-slot1` cleanly (`0.00 CU/hr`).

## Post-Run Handoff

1. Pull `checkpoints/exp_a01_a12_proxy/step_002000_ema.pt` to `D:\tmp\exp-a01-a12-milestones\step_002000_ema.pt`.
2. Hand off to Agent 2 for **NorthStar v0.3 (`261p`) + `suite31_hw` (`90p`) ONLY** (per user standing directive — no v0.2).
3. Write `OUTCOME.md` with PROMOTE / DISCARD verdict for `iter24_orchestral_boost` flagship architecture.
