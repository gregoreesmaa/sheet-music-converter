# Experiment — Noisy-Student v4 Wave 9 Strict Multi-Staff `bekern-full` Harvest (`iter23_s2 step_002000_ema.pt`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-04T06-00-ns-v4-wave9-iter23-2k-multistaff-t4`
- **Teacher:** `checkpoints/iter23_s2/milestones/step_002000_ema.pt` (NEW ALL-TIME CHAMPION: `NS 57.71`, `HWM 40.38 / 25% CFR`, `HW11_valid 0.5151 / 0.4510`, `4/4 NC PASS`)
- **Target:** `1,400` fresh `3/4/5+`-staff `19c–21c` real-HW manuscripts (disjoint from Waves 6–8, `0` `polona_pl`, `0` NC/Gallica, `0` eval overlap)
- **Budget:** `SOFT_BUDGET_MINUTES = 85` (`4` chunks across `2× T4 FP16`, safely inside `1.75h` remaining weekly GPU quota)
- **Strict Anti-Poisoning Gate:** `_passes_strict_bekern_full_multistaff_gate` (`s00[0]=="<schema:full>"`, zero secondary `<schema:*>`, `<staff-def>` header, `<staff>` body, `header_staff_def_count == modal_body_staves`)
