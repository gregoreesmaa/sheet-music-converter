# 2026-12-17T22-25-iter38-clean-guarded-s2 — UniOMR-144M `iter38` Clean Unpoisoned + Guarded S2

- **Status:** `PLANNED → RUNNING` (Local RTX 4080 SUPER, `$0 / 0.00` Dec 2026 Colab CU)
- **Warm-Start Checkpoint:** `D:\tmp\uniomr-144m-iter35\uni_omr_v2_ema_step016000.pt` (clean reset bypassing aborted `iter37` which had un-detached `TagInsertEditorHead` gradient corruption)
- **Hypothesis:** Fixing all 10 root causes surfaced by `iter37 @ 4k` forensics + 5 deep audits (detached `TagInsertEditorHead` + normalized loss + `0.05` weight, `QueryBoundedSpatialBias` wired into eval + `bar_kv_rewind`, `--jepa-loss-weight 0.15`, disabling dead `Upgear`/`SystemRibbon` & saturating `LearnableTaskWeights`, `OnlineHPO` CE-only gap, `lr_coupled_ema` warmup-only, `<transpose>` abbreviation/chromatic retention, 1-voice percussion Guard `0b`, `bar_kv_rewind` `text_span_loop` + `zero_bar_eos` guards) AND adding all 3 `iter38` multi-staff HW upgrades (`v15_iter38` staff-stratified real HW, zero-sync `DirectedRealHWStyleTransfer`, `hwsim_max_parts=24` + `hw-score-sim` `xstaff` beaming & `2–3 sp` inter-staff piercing) under our **v17 unbypassable Meta-Guardrails** will cleanly beat `iter35_16k` (`NS 64.03`, `HWM 48.77`, `CFR_max 10.53%`) with zero train/test overlap.

## Quick Links
- Execution plan, exact command, gates, and decision tree: [`PLAN.md`](PLAN.md)
- Outcome: `OUTCOME.md` *(pending)*
- Local checkpoints: `D:\tmp\uniomr-144m-iter38\`
