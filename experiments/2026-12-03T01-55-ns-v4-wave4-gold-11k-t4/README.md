# Experiment — Noisy-Student v4 Wave 4 GOLD + Modern 11k Harvest on Kaggle 2× T4 (`2026-12-03T01-55-ns-v4-wave4-gold-11k-t4`)

- **Experiment ID:** `2026-12-03T01-55-ns-v4-wave4-gold-11k-t4`
- **Provider / Hardware:** Kaggle free `2× Tesla T4` (`cc=7.5`, `14.56 GiB` each, **strict `--fp16 --no-bf16`**, `SOFT_BUDGET_MINUTES = 630` = `10.5 h`, unpack to `/tmp` `< 15 GB` disk)
- **Kernel:** `gregoreesmaa/omr-ns-v4-wave4-gold-11k-t4`
- **Teacher Checkpoint:** `checkpoints/iter18_s2/milestones/step_004000_ema.pt` (`NS=47.32`, `HWM=31.31`, `HW=0.3317`)
- **Code Commit:** `d2a3b5c`+ (includes single-transfer CPU `v_logits` speedup = `20–30%` faster T4 decode)
- **Input Archive (HF):** `datasets/iter20/ns_v4_wave4_input.tar` (`5,000` fresh deduplicated pure-HW pages)
- **Output Prefix (HF):** `datasets/iter20/real_hw_pseudo_v4_wave4_t4/`
- **Run Ledger (HF):** `runs/2026-12-03T01-55-ns-v4-wave4-gold-11k-t4.json`

## Target Mix (`5,000` Pages, `VARIANCE.md`-Compliant, `0` Overlap with Waves 1–3 & Eval)

1. **Priority 1 (`1,807` XML/score-backed GOLD candidates from `gold_candidates_ranked.jsonl`):**
   - `is_file_on_disk=true` + verified digital score (`.musicxml`/`.mxl`/`.mscx`/`.krn`), prioritizing `T4` string quartets, `T5` lieder/choral, `T3` piano, `19c–20c`, with Bach capped at `300` (`16.6%` of P1, `6.0%` of total).
   - Preserves full GOLD alignment metadata (`matched_digital_score_path`, `priority_tier`, `rism_id`, `canvas_idx`, `orig_path`) in every accepted manifest row so accepted P1 pages feed directly into `align_gold_via_bekern.py`.
2. **Priority 2 (`3,193` fresh real-HW pages from `unified_real_hw_new_11k.jsonl`):**
   - `1,067` `20c_21c` pages (100% of available fresh modern manuscripts) + `2,126` balanced `19c` pages across `archive_modern_20c21c`, `archive_intl_pdm`, `archive_onb_loc_bach`, `archive_bsb_sbb`, `archive_slub`, and `real_hw_expanded`.
3. **Key Fixes Over Wave 3:**
   - Passes `--include-noisy-archives` so pre-verified modern-HW archives (`polona_pl`, `nifc_polish_hw`, `internet_archive`) are NOT silently dropped before decoding (fixing Wave 3's 70% silent pre-filter drop), while still enforcing all strict visual HW, digital-typeset, confidence (`mtp_acc >= 0.93`, `mean_logprob >= -0.09`), `EvalLeakageGuard`, `check_commercial_purity`, and `assembly-serialize bekern-decode` gates.
   - Fixes resume-merge hygiene by downloading prior completed HF chunk manifests before writing the rolling merged manifest.
   - Sets `HF_XET_HIGH_PERFORMANCE=1` for fast archive download.
