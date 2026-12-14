# Progress — `rlvr-megacorp-10k`

## Timeline & Completed Milestones
1. **Full 250k Mega-Corpus Music-Only Prune (`2026-12-05`, `prune_megacorp_music_only.py`):**
   - Scanned **`250,314`** raw downloaded pages across all Mega-Corpus fleets → retained **`210,222` (`83.98%`)** verified music pages (`manifest_all_fleets_music_only.jsonl`, `0` raw files deleted).
2. **Strict Pure-HW Repack & Split (`2026-12-05`, `repack_rlvr_10k.py`, `264.3 s`):**
   - Applied `is_pure_hw_strict()` (`PRINT_EXCLUDE_SUBS` + explicit manuscript cues on mixed archives) to split **`44,496`** archival prints into `megacorp_archival_prints_music_only.jsonl` and pack **`10,000`** era/staff-balanced pure-HW pages (`3,381` unique works across `12` archives) into **`D:\tmp\mega_corpus_200gb\rlvr_megacorp_unlabeled_10k.tar`** (`2.702 GB`).
   - Rendered 12-tile blind eyeball QA contact sheet (`rlvr_megacorp_10k_eyeball.jpg`) and staged the `.tar` on HF Private Hub.
3. **Downstream RLVR & Consensus Consumers (`2026-12-05..14`):**
   - **`EXP-L6-Unified` (`2026-12-05`, `PROMOTE`):** `RLVR-Next` on `iter25_s2 4k` EMA using `rlvr_megacorp_unlabeled_10k.tar` set a new all-time `24/24`-NC record (`NS v0.3 = 55.75`).
   - **`EXP-L6b` (`2026-12-06`, `PROMOTE`):** `RLVR-Next` on `iter26b_s2 4k` EMA (`400`-step cap) reached **`NS v0.3 = 57.75`** (`#2` all-time `24/24`-NC, all-time `M_geom = 71.46` at `200`, `HWM = 45.10 / 44.23`, `med_wFPP = 15.0`, `HW11v_photo = 0.5015`).
   - **`EXP-L6c` (`2026-12-07`, `DISCARD`):** Post-WSD `RLVR-Next` on already-cooled `iter27_s2 6k` regressed `NS v0.3` (`59.88 -> 58.11`, `-1.77`) — proving RLVR must run pre-cooldown or jointly (`train_joint_sft_rlvr.py`), not post-WSD.
   - **`EXP-D21` / `EXP-D31` (`2026-12-13..14`, `LIVE`):** Currently being decoded on Kaggle `2×T4` (`omr-exp-d21-preeng-s0`) for `20c_21c` dual-teacher consensus extraction (`$0 / 0 CU`).
