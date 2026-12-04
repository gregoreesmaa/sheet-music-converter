# OUTCOME — `EXP-A01+A12` Wave-A Architectural HW-Boost Proxy (`2,000` Steps)

- **Experiment ID:** `2026-12-04T09-46-exp-a01-a12-arch-hw-proxy`
- **Verdict:** **`DISCARD`** (do NOT promote `ColumnarStaffRectifier` or `StructureVerifyHead+EosProgressGate` into `iter24+` flagships; checkpoints pruned from HF)
- **Hardware:** Colab Slot 1 (`exp-a01-a12-slot1`, `NVIDIA A100` 40 GB, `2,000 / 2,000` steps `rc=0`, VM cleanly terminated at `0.00 CU/hr`, ~19 CU total)
- **Codebase Commit:** `e7ffcbb` (with `42c1f6a` opt-in modules)
- **Warm-Start:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt`
- **Dataset:** `datasets/iter23/` (`18,362` pure `<staff-def>` `bekern-full` rows, `v9_iter23`, exact apples-to-apples comparator vs `iter23_s2 4k`)

## Apples-to-Apples Evaluation (`suite31_hw` `90p` + NorthStar v0.3 `261p` ONLY)

| Model | NorthStar v0.3 `NS` | `Tier-W` | `HWM` (`CFR_HWM`) | `ALS` (`CFR`) | `RWP` (`CFR`) | `20c_21c` (`CFR`) | `NC` Pass | `suite31_hw` `PR` (clean/photo) | `suite31_hw` `HW11_valid` (clean/photo) | `suite31_hw` `HW14` (clean/photo) |
|---|---|---|---|---|---|---|---|---|---|---|
| `iter23_s2 2k` (warm-start) | **`52.47`** | — | **`40.38`** (`25.0%`) | `89.22` | — | `53.76` | `22/24` | — | **`0.5151 / 0.4510`** | **`0.4248 / 0.3715`** |
| `iter23_s2 4k` (+2k baseline) | `49.03` | — | `38.96` (`35.0%`) | `89.62` | — | `54.24` | `22/24` | — | `0.5023 / 0.4186` | — |
| **`EXP-A01+A12 2k` (this run)** | `47.85` (`-1.18` vs `4k`) | `51.45` | `36.96` (`35.0%`, `-2.00`) | `88.11` (`4.65%`) | `73.69` (`17.72%`) | `54.53` (`37.5%`) | `22/24` | `0.9303 / 0.9318` | `0.4757 / 0.4067` (`-2.66/-1.19 pp`) | `0.3939 / 0.3380` |

*(Internal val at step 2000 EMA was `composite_ser=0.3718`, `fp SER=0.2534/F1=0.9011`, `fp_hw SER=0.5167/F1=0.7339` — another clear reminder that internal held-out val cannot substitute for real OOD `NorthStar v0.3` + `suite31_hw`.)*

## Root-Cause Takeaway

1. **Both OOD benchmarks regressed cleanly vs the exact `+2k` baseline (`iter23_s2 4k`):** `-1.18` NorthStar v0.3 `NS`, `-2.00` `HWM`, `-1.51` `ALS`, and `-2.66 / -1.19 pp` `suite31_hw` `HW11_valid`, while adding `~30%` inference latency overhead.
2. **Validates keeping `iter24_s2` clean of Wave-A modules** and focusing compute on data diversity (`datasets/iter24/`, `EXP-U02` real substrates), `EXP-U05` KL-Lock, and Verifier-v23 RLVR (`EXP-L3`, which already hit `NS v0.3 = 54.80`, `HWM = 41.58`, `20.0% CFR_HWM` at step 200).
3. **Cleanup:** `checkpoints/exp_a01_a12_proxy/` pruned from HF Private Hub to reclaim `~4 GB` storage headroom.
