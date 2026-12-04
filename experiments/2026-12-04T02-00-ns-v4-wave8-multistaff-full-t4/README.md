# Experiment — Noisy-Student v4 Wave 8 Strict Multi-Staff `bekern-full` Real-HW Harvest (`EXP-L2b step_000600.pt`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-04T02-00-ns-v4-wave8-multistaff-full-t4`
- **Teacher:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (clean true-`bekern-full` teacher, `NS 54.23`)
- **Target:** `2,800` fresh `3/4/5+`-staff real-HW manuscripts (`T4` SQ, `T5` vocal+piano, 3-staff piano, chamber; `0` `polona_pl`, `0` NC/Gallica, `0` eval/Wave6-7 overlap)
- **Strict Anti-Poisoning Gate (`_passes_strict_bekern_full_multistaff_gate`):** Requires `s00[0] == "<schema:full>"`, zero secondary `<schema:*>`, `<staff-def>` in header, and for `>=2` staves: `<staff>` in body AND `header_staff_def_count == modal_body_staves`!
