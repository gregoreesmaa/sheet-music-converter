# Quality — `bnf-gallica`

- **Quality Enum:** `GOLD_VERIFIED` *(human-transcribed ground-truth full-page and system-level handwritten Debussy manuscripts; excluded from training solely on legal/ToS grounds, not data quality)*

## Measured Quality & Verification
- **Ground-Truth Provenance:** Human-engraved/human-transcribed symbolic ground truth paired with high-resolution archival manuscript scans (e.g., `6650×2874` px) of Claude Debussy's autographs and manuscripts (`33` train works, `4` held-out eval works).
- **Split Integrity:** Strict work-level split verified in both `D:\tmp\debussy-omr\train_pages\manifest.json` and `D:\tmp\real-hw-train-debussy\split_manifest.json` with `"overlap": []` (`0` shared works between train and eval).
- **Conversion Yield (System-Level):** `440 / 455` systems converted cleanly to `bekern` (`96.7%`), `+1` rescued piano system, `15` skipped (`3.3%`), yielding `173` `hybrid_staff_rows`.
- **Orientation Mix (Full-Page):** `89 / 94` portrait (`94.7%`), `5 / 94` landscape (`5.3%`).
- **Training Eligibility:** **Ineligible (`0` rows)** despite `GOLD_VERIFIED` label quality due to BnF Gallica non-commercial reuse ToS.
