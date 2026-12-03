# OUTCOME — Iter 20 Pure `bekern-full` 6k SFT (`iter20_s2`)

**Final Status:** `SUPERSEDED -> iter21`  
**Verdict:** **`ITERATE` (Superseded at `step 1,041 / 6,000` on slow L4 by strictly superior `iter21` on H100/A100)**

## Summary

- `iter20_s2` validated the full `iter20` pure `bekern-full` pipeline (`--require-bekern-full-gt`, `text_mode_gate_pos_weight=32.0`, `--aug-curriculum-ramp`, `--max-image-repeats 4`, `--curriculum fullpage`) and drove training loss cleanly from `1.28 -> 0.76..0.86` (`ce=0.56..0.59`, `txt 2.41 -> 0.82..1.10`) through `step 1,041`.
- **Key Engineering Catch Promoted to `iter21`:** Caught & fixed a critical stratification bug at `step 11` (`v7_hw85_full` zero-weighted all `11,850` printed rows under self-contained tar paths) by introducing `--stratified-preset v8_iter20_pure` (`b28c08c`).
- **Reason for Early Stop:** `iter20-slot1` had fallen back to Colab L4 (`3.5–6×` slower than A100/H100), and before `step 2000`, Agent 3 completed & synced **`iter21`** (`16,814` pure `bekern-full` rows, `23×` more real-HW `16 -> 372`, `2,633` `hw_sim` incl. `EXP-D9`, 3 more `[P1]` quotas cleared, Exit-0 v3 audit).
- **Next Action:** Immediately pivoted Colab Slot 1 to **`iter21_s2`** (`H100 -> A100` ONLY, no L4 fallback), warm-started via RLVR→SFT iterative distillation from **`EXP-L2b step_000600.pt`** (`NS 54.23`, `CDR 92.38`, `RWP 91.78`, `HW11_valid 0.4830`, `4/4 NC PASS`).
