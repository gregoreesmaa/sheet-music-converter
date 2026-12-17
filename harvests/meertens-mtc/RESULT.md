# RESULT — `meertens-mtc`

- **Outcome Enum:** `EXHAUSTED`
- **Probed:** `3,755` NLB song IDs (`13,605` recto/verso JPEG scans in `MTC-OGLSCANS-1.0`; `17,175` unique `_01.krn` in `MTC-FS-INST-2.0` + `MTC-FS-1.0`)
- **Paired Candidates:** `3,402`
- **Converted & Verified (`D:\tmp\iter36_meertens_mtc_hw.jsonl`):** **`1,874`** (`1,008` strictly single-sheet `<= 2` scans + `866` multi-sheet with verified staff-free pure-lyrics `_03.jpg`)
- **Rejected / Skipped:** `872` (`857` `multipage_music_on_p3`, `13` `low_staff_signal`, `2` `rotated_vertical_staves`)
- **Eval-Leakage Drops (`dHash <= 10`):** `656` (conservative perceptual-hash drops against NorthStar v0.3 / Vault-60 / `suite31_hw`)
- **Verdict:** Ready for **STRICT `EU_LOCAL_ONLY`** private training on local RTX 4080 SUPER (`private_train_art4=True`, `art4_slug="meertens-mtc"`, `eu_local_only=True`, `retention_ttl_days=30`). Zero US cloud upload; zero redistribution.
