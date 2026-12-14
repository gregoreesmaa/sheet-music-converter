# Goal — `rlvr-megacorp-10k`

## Objective
Curate, screen, era/staff-balance, and package a compact, commercial-clean **10,000-page pure-handwritten music-only unlabeled archive** (`rlvr_megacorp_unlabeled_10k.tar`) drawn from the `250,314`-page `mega_corpus_200gb` IIIF/open-archive harvest to power:
1. **Unlabeled Online RLVR (`RLVR-Next`: `DAPO` + `DensePRM` + `MVSC` + `PolicyEMA` + `--expr-preserve-weight 0.25`)** on real historical handwritten manuscripts without requiring paired symbolic ground truth (`EXP-L6-Unified`, `EXP-L6b`, `EXP-L6c`, and `train_joint_sft_rlvr.py`).
2. **Dual-Teacher Consensus Pseudo-Labeling (`EXP-D21` / `EXP-D31`):** High-confidence `20c_21c` real-HW pseudo-label extraction (`omr-exp-d21-preeng-s0`) to unlock `VARIANCE.md v5` `real_hw 20c_21c >= 35.0%` headroom for additional `<=18c/19c` GOLD manuscripts.

## Target Constraints
- **Pure-HW Purity:** Strict exclusion of covers, blank pages, blank staves, unsplit double spreads, and vintage engraved prints (routed separately to `megacorp_archival_prints_music_only.jsonl` / `pre-engraved-archival-prints`).
- **Era & Multi-Staff Balance:** `>= 45%` `20c_21c`, `>= 30%` `19c`, `<= 25%` `<=18c`, and `>= 85%` `3+`-staff systems to directly target `OMR-NorthStar v0.3` `HWM` multi-staff weaknesses.
- **Compact Cloud Streaming:** Single `.tar` shard (`max_edge <= 1536`, JPEG `q=80`, `~2–3 GB`) for zero-stall Colab A100 / Kaggle `2×T4` streaming.
