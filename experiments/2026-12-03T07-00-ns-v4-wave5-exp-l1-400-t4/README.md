# Experiment — Noisy-Student v4 Wave 5 Upgraded Teacher (`EXP-L1 step_000400`) Harvest on Kaggle 2× T4 (`2026-12-03T07-00-ns-v4-wave5-exp-l1-400-t4`)

- **Experiment ID:** `2026-12-03T07-00-ns-v4-wave5-exp-l1-400-t4`
- **Provider / Hardware:** Kaggle free `2× Tesla T4` (`cc=7.5`, `14.56 GiB` each, **strict `--fp16 --no-bf16`**, `SOFT_BUDGET_MINUTES = 630` = `10.5 h`, unpack to `/tmp` `< 15 GB` disk)
- **Kernel:** `gregoreesmaa/omr-ns-v4-wave5-exp-l1-400-t4`
- **Teacher Checkpoint:** **`checkpoints/exp_l1_grpo_rlvr/step_000400.pt`** (`NS=54.86`, `HWM=37.24`, `CFR=25%`, `4/4 NC PASS` — upgraded from `iter18_s2 4k` after proving **`~2×` higher acceptance rate `9.4%` vs `5.1%`** on local Batch 2!)
- **Input Archive:** Private Kaggle Dataset `gregoreesmaa/omr-ns-v4-wave5-input` (`/kaggle/input/omr-ns-v4-wave5-input/`, `5,000` fresh deduplicated pure-HW pages, `2,065.94 MB`; zero HF private-storage footprint while `iter19_s2` & `EXP-L2` actively sync checkpoints; metadata also backed up on HF `datasets/iter20/ns_v4_wave5_input.meta.json`)
- **Output Prefix (HF):** `datasets/iter20/real_hw_pseudo_v4_wave5_t4/`
- **Run Ledger (HF):** `runs/2026-12-03T07-00-ns-v4-wave5-exp-l1-400-t4.json`

## Target Mix (`5,000` Pages, `VARIANCE.md`-Compliant, `0` Overlap with Waves 1–4 & Eval)

1. **Priority 1 (`913` remaining fresh XML/score-backed GOLD candidates from `gold_candidates_ranked.jsonl`):**
   - `is_file_on_disk=true` + verified digital score on disk, prioritizing `T4_string_quartet` (`72`), `T5_vocal_piano_lieder` (`46`), `T3_keyboard_piano` (`324`), `T_other_multistaff` (`471`), with Bach capped at `150` (`3.0%` of total Wave 5).
   - Preserves full GOLD alignment metadata (`matched_digital_score_path`, `priority_tier`, `rism_id`, `canvas_idx`, `orig_path`) in every accepted manifest row for downstream `align_gold_via_bekern.py`.
2. **Priority 2 (`4,087` fresh real-HW pages from `unified_real_hw_new_11k.jsonl`):**
   - `374` `20c_21c` + `2,394` `19c` + `1,319` `18c19c`, round-robin balanced across `archive_intl_pdm` (`1,238`), `archive_bsb_sbb` (`1,011`), `real_hw_expanded` (`607`), `archive_onb_loc_bach` (`519`), `archive_modern_20c21c` (`366`), and `archive_slub` (`346`).
3. **Era Balance:** **`63.6%` `19c–21c`** (`2,757` `19c` + `425` `20c_21c` + `1,818` `18c19c`).
4. **Purity & Guardrails:** `0` overlap with Waves 1–4 + prior manifests (`10,885` excluded keys), `0` eval leaks (`EvalLeakageGuard`), `100%` commercial-clean (`PDM 1.0`, `PD (author_death<=1950)`, `PD (pre-1900_ms)`), `--include-noisy-archives`, strict `--fp16 --no-bf16` on `2× Tesla T4`.
