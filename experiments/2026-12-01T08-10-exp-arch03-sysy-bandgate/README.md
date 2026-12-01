# `2026-12-01T08-10-exp-arch03-sysy-bandgate` — Reactivate `SysYHead` + `StaffSegHead` + Zero-Init `CrossAttnBandGate` (`EXP-ARCH-03`)

- **Experiment ID:** `2026-12-01T08-10-exp-arch03-sysy-bandgate` (`EXP-ARCH-03`, Wave 21)
- **Status:** `COMPLETED -> PROMOTE` (see [OUTCOME.md](OUTCOME.md))
- **Priority:** `P1`
- **Primary Platform:** **Modal A100** (or Local RTX 4080 SUPER `--no-cudnn`, `VRAM <= 13.8 GB`)
- **Baseline:** `iter16b_s2` `4k` EMA (`HW 0.2765 / 0.2538`, faint-sepia 3-piece mean `0.090`, `TokLCS 0.353`, `NS 34.42`, `HWM 25.01`)

## Hypothesis
Code audit proved `SysYHead` and `StaffSegHead` already exist in `UniOMRv2Net` yet are bypassed on 100% of `iter16b` training steps (`_skip_dead_aux_heads`). Reactivating both heads (0% inference cost), adding a zero-init learnable vertical band-focus logit bias (`CrossAttnBandGate`, `<0.05M` params, exact step-0 identity) on YOCO cross-attention banks `(0, 3, 7)`, enforcing training-only cross-attention centroid monotonicity, and pairing sepia contrast normalization across train+eval will collapse the 45–50% exact-`n_sys` cross-staff drift cliff and rescue the faint-sepia hairline stratum (`0.090 → 0.35+`).

## Quick Links
- [PLAN.md](PLAN.md)
- Source design: `D:\tmp\exp_design_17\exp1_arch_visual.md` (`EXP-ARCH-03`) & `exp3_loss_ordering_rlvr.md` (`EXP-L2`)
- HF paths: `checkpoints/2026-12-01T08-10-exp-arch03-sysy-bandgate/`, `evals/2026-12-01T08-10-exp-arch03-sysy-bandgate.json`, `runs/2026-12-01T08-10-exp-arch03-sysy-bandgate.json`
