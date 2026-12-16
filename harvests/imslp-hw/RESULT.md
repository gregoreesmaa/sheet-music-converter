# Result — IMSLP Handwritten Manuscript Crosswalk (`imslp-hw`)

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Summary Numbers
| Metric | Measured Value |
|---|---:|
| IMSLP `Category:Manuscripts` total indexed | `27,263` pages (`12,363` wikitext parsed) |
| Allowlisted PD MSS crosswalk (`imslp_mss_full_allowlisted.jsonl`) | **`2,265` works / `2,773` files** (`2,258` concrete upstream IDs) |
| Crosswalk era split (`2,265` works) | `19c: 1,689` (`74.6%`), `<=18c: 404` (`17.8%`), `20c_21c: 172` (`7.6%`) |
| Digital-score GOLD candidates identified | `86` (initial) / `80` (full crosswalk; `65` concrete IDs) |
| Wave 1 downloaded (`imslp_sbb_wien_gold1/`) | `36` works / `494` `.jpg` canvases on disk |
| Wave 2 downloaded (`imslp_mss_gold_w2/` + `wien_gold_w2/`) | `10` W2 (`91` `.jpg` + `10` `.mxl`) + `22` Wien W2 (`269` `.jpg` + `69` scores); `100%` `19c` |
| **2026-12-16 CPU Model-Free v2 (`D:\tmp\rism-gold-aligned-imslp-nifc-v2\`)** | **`+2` eyeball-verified GOLD pages** (`SBB_PPN846685914` Mendelssohn SQ Op. 13 `c004`–`c005`, `19c`, `T4_quartet_satb`, `audit_hw_variance.py` `PASS`) out of `29` works / `257` pages attempted |
| Active rows in `uni_fullpage_v3_140m_v5.jsonl` | **`22`** (`21` `real_hw_gold` + `1` `pre_engraved` `ia_imslp`) |
| Active rows in `uni_fullpage_iter29.jsonl` | `25` (`21` `real_hw_gold` + `4` `pre_engraved` `ia_imslp` / photo variants) |

## Bottleneck / Next Action
1. **Ready to Merge (`+2` GOLD pages):** Merge `D:\tmp\rism-gold-aligned-imslp-nifc-v2\manifest.jsonl` (`2` eyeball-verified 19c Mendelssohn String Quartet Op. 13 `4st × 4sys` pages, `audit_hw_variance.py` `PASS`) into the next full-page training manifest (with `photo-degrade` 65/35 pairing). Remaining W2/Wien W2 works are overwhelmingly 1-staff partbooks or staff-count-mismatched choral editions (`238/257` `rej_staff_count_mismatch`) and require partbook-aware single-staff alignment rather than full-score model-free DP.
2. **Untapped Crosswalk Tail:** Over `2,200` allowlisted PD MSS works (`2,773` files, including `172` `20c_21c` works and `1,689` `19c` works) remain unharvested in `imslp_mss_full_allowlisted.jsonl` and can be pulled directly from upstream IIIF hosts (`SBB`, `SLUB`, `ÖNB`, `BSB`) for unlabeled HW / RLVR or expanded digital-score matching.
3. **Alignment Attrition:** Wave 1 exhibited high staff-count mismatch attrition (`221 / 279` canvases rejected in `imslp_sbb_wien_gold1/summary.json`), typically due to part-score vs full-score layout differences or title/blank pages.
