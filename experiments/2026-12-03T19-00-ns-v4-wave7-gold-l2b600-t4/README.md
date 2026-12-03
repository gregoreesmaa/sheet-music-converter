# Experiment — Noisy-Student v4 Wave 7 XML-Backed GOLD `bekern-full` Harvest (`EXP-L2b step_000600.pt`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-03T19-00-ns-v4-wave7-gold-l2b600-t4`
- **Kernel:** `gregoreesmaa/omr-ns-v4-wave7-gold-l2b600-t4` (strict `--fp16 --no-bf16`)
- **Teacher:** `checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000600.pt` (`NS 54.23`, `CDR 92.38`, `RWP 91.78`, `S_expr 0.6094`, `HW11_valid 0.4830`, `4/4 NC PASS`)
- **Input:** Private Kaggle Dataset `gregoreesmaa/omr-ns-v4-wave7-input` (XML-backed GOLD priority queue: `T4` SQ + `T5` vocal+piano + `T3` piano, `0` `polona_pl` printed editions, `0` NC/Gallica, `0` eval overlap)
- **Output Prefix (HF):** `datasets/iter20/real_hw_pseudo_v4_wave7_gold_l2b600_t4/`
