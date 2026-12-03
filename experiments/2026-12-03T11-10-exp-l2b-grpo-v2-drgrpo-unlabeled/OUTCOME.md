# OUTCOME — EXP-L2b Verifier-v2 + Dr. GRPO + 70% HW/`T4` + 30% Unlabeled Real-HW

**Final Status:** `COMPLETED (800 / 800 steps, rc=0)`  
**Verdict:** **`PROMOTE` (`step_000600.pt` — New All-Time `bekern-full` NorthStar Record `NS = 54.23`, `Tier-W 67.11`)**

---

## 1. Measured Results Table (Apples-to-Apples vs `iter19_s2 2k EMA`, `--max-sys-overrun -1`)

Evaluated by Agent 2 on RTX 4080 SUPER (`117p` NorthStar v0.2, `6144/1536`; `90p` `suite31_hw`):

| Milestone | NS (v0.2) | Tier-W NS | CDR | ALS | RWP | HWM (`CFR`) | `S_expr` | NC (`4/4`) | `suite31` PR (C/P) | `suite31` HW11_valid (C/P) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| **Baseline (`iter19_s2 2k`)** | 51.98 | 64.97 | 91.29 | 86.07 | 90.88 | 34.01 (30.0%) | 0.595 | **4/4 PASS** | 0.9795 / 0.9526 | 0.4653 / 0.3999 |
| `EXP-L2b step_000200` | 51.88 | — | 91.83 | 86.40 | 91.55 | 33.48 (30.0%) | 0.6000 | **4/4 PASS** | **0.9798 / 0.9766** | 0.4743 / 0.4049 |
| `EXP-L2b step_000400` | 53.45 | 59.37* | 91.55 | 86.83 | 91.57 | 33.50 (25.0%) | 0.6023 | **4/4 PASS** | 0.9776 / 0.9760 | 0.4670 / 0.3853 |
| **`EXP-L2b step_000600` (PEAK)** | **54.23** | **67.11** | **92.38** | 87.00 | **91.78** | **34.63 (25.0%)** | **0.6094** | **4/4 PASS** | **0.9799 / 0.9740** | **0.4830 / 0.3967** |
| `EXP-L2b step_000800` | 53.40 | 66.91 | 92.15 | **88.00** | 91.70 | 32.98 (25.0%) | 0.6083 | **4/4 PASS** | 0.9756 / 0.9700 | 0.4778 / 0.3963 |

*(All milestones: `0` truncated, `0` no_eos, `4/4 NC PASS / 0% NMHR`, `100%` clean DecOK.)*

---

## 2. Key Scientific Takeaways

1. **Dr. GRPO + Verifier v2 + 30% Unlabeled Real-HW Eliminated Collapse:** Unlike GRPO v1 (`EXP-L2`), which drifted sharply between steps `400 -> 800`, `EXP-L2b` climbed strictly monotonically through `step 600` (`51.88 -> 53.45 -> 54.23`) and plateaued cleanly at `step 800` (`53.40`, `ALS` still climbing to `88.00`) with zero NC drift (`4/4 PASS` at every step) and zero truncations.
2. **All-Time Records Shattered (`step_000600.pt`):** `Tier-W NS 67.11` (beats `EXP-L1 400`!), `CDR 92.38 (0% CFR)`, `RWP 91.78 (0% CFR)`, `PR clean 0.9799`, `PR photo 0.9766` (at `200`), `HW11_valid clean 0.4830` (`+1.06%` over `EXP-L1 400`!).
3. **RLVR Saturation Ceiling on `iter19_s2 2k`:** `step 600 -> 800` saturated `HWM` (`34.63 -> 32.98`), confirming the next jump requires **RLVR→SFT iterative distillation** (`iter21_s2` & `iter22_s2` warm-started from `EXP-L2b step_000600.pt` on 100% pure `bekern-full` + `pos_weight=32.0` + `745` real-HW) followed by **`EXP-L3`**!

## 3. Artifacts & Next Action Taken

- **Winning Checkpoint:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (HF & `D:\tmp\exp-l2b-milestones\step_000600.pt`)
- **Next Action:**
  1. Promoted `EXP-L2b step_000600.pt` as RLVR→SFT warm-start for **`iter21_s2`** (Colab Slot 1 A100) and **`iter22_s2`** (Colab Slot 2 A100/H100).
  2. Stopped `EXP-L2b_ext` early after `step 800` saturation (`54.23 -> 53.40`) to invest Slot 2 A100 directly in **`iter22_s2`** (`17,855` pure `bekern-full` rows, `745` real-HW, `200` hard chord-over-lyric NCs).
