# Experiment — Noisy-Student v4 Wave 10 Mega-Corpus GOLD `bekern-full` Harvest (`EXP-L3 step_000400.pt`, Kaggle 2× T4 FP16)

- **Experiment ID:** `2026-12-05T00-00-ns-v4-wave10-megacorp-gold-t4`
- **Status:** `READY_TO_PUSH` (push immediately at `2026-12-05T00:00Z` when Kaggle 30h GPU quota refreshes; swap teacher if `iter24_s2` beats `EXP-L3 400`)
- **Teacher:** `checkpoints/exp_l3_grpo_v23_iter23/step_000400.pt` (ALL-TIME CHAMPION: `NS v0.3 55.77`, `HWM 42.27`, **`15.0% CFR_HWM`**, `0` trunc/no_eos across 261p)
- **Input:** Private Kaggle Dataset `gregoreesmaa/omr-ns-v4-wave10-input` from `GOLD-MegaCorp-v3` `wave10_gold_priority_queue.jsonl` (unseen `2–6` staff `19c–21c` Mega-Corpus pages whose composers have `>= 10` works in `shingles.sqlite`, `0` `polona_pl`, `0` NC/Gallica, `0` eval/Vault-60/Waves 4–9 overlap)
- **Strict Anti-Poisoning Gate:** `_passes_strict_bekern_full_multistaff_gate` enabled; feeds directly into `EXP-U01` interior-shingle GOLD retrieval!
