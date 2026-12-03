# Experiment — Noisy-Student v4 Wave 6 `bekern-full` 20c–21c `PDM 1.0` Harvest on Kaggle 2× T4 (`2026-12-03T12-00-ns-v4-wave6-20c21c-full-t4`)

- **Experiment ID:** `2026-12-03T12-00-ns-v4-wave6-20c21c-full-t4`
- **Status:** `READY_TO_PUSH` (push immediately when `Wave 5` finishes on Kaggle 2× T4; swap teacher to `EXP-L2b` if promoted by Agent 2 before launch)
- **Provider / Hardware:** Kaggle free `2× Tesla T4` (`cc=7.5`, `14.56 GiB` each, **strict `--fp16 --no-bf16`**, `SOFT_BUDGET_MINUTES = 600` = `10.0 h`, unpack to `/tmp` `< 15 GB` disk)
- **Kernel:** `gregoreesmaa/omr-ns-v4-wave6-20c21c-full-t4`
- **Teacher Checkpoint:** **`checkpoints/exp_l2b_grpo_v2_drgrpo_unlabeled/step_000400.pt`** (`bekern-full` `746`-vocab, **all-time `bekern-full` record `NS 53.45`**, `CDR 91.55 / 0% CFR`, `RWP 91.57 / 0% CFR`, `S_expr 0.6023`, `CFR_HWM 25.0%`, `4/4 NC PASS`)
- **Input Archive:** Private Kaggle Dataset `gregoreesmaa/omr-ns-v4-wave6-input` (`2,162` brand-new `20c_21c` `PDM 1.0` real-HW pages from `D:\tmp\hw_scale_100x\archive_20c21c_boost\manifest.jsonl`, `619 MB`, `0` eval overlap, `0` duplicates)
- **Output Prefix (HF):** `datasets/iter20/real_hw_pseudo_v4_wave6_20c21c_full_t4/`
- **Run Ledger (HF):** `runs/2026-12-03T12-00-ns-v4-wave6-20c21c-full-t4.json`

## Key Upgrades over Wave 5
1. **Native `bekern-full` (`746`-vocab, Layer 0+1+2+3, `layer_mask=15`):** Uses our upgraded `harvest_real_hw_pseudolabels.py` (`4cd3d7c+`) which auto-detects `bekern-full` checkpoints, validates against `bekern_full.FULL_VOCAB` + Layer-3 free-text spans, and emits pure `bekern_version="full"` rows directly usable in `iter20`/`iter21`.
2. **100% `20c_21c` `PDM 1.0` Era Boost (`VARIANCE.md` v3 §3.1):** Directly closes the `20c_21c >= 35%` real-HW era floor with 2,162 clean commercial-allowlisted 20c–21c manuscripts (`2,156` `rism:onb_vienna`, `4` `wikimedia_commons`, `2` `internet_archive`).
3. **100% 14-Field Canonical Row Schema (`VARIANCE.md §6.2`):** Preserves `era`, `style`, `purpose`, `tier`, `orientation`, `capture`, `source_id`, `license`, `archive`, `composer`, `orig_path` in every accepted row.
