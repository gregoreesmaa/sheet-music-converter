# Quality — IMSLP Handwritten Manuscript Crosswalk (`imslp-hw`)

- **Quality Enum:** `GOLD_VERIFIED` *(for the `21` promoted `real_hw_gold` full pages in `uni_fullpage_v3_140m_v5.jsonl`; Wave 2 `91` downloaded canvases are currently `WEAK_METADATA_ONLY` awaiting single-page forced alignment)*

## Quality Breakdown
| Tier | Pages | Details |
|---|---:|---|
| `GOLD_VERIFIED` | `21` | `18` Wienbibliothek Schubert Winterreise autograph pages (`MHc-5391_vlid435712/c010..c044`) + `2` BSB (`bsb00108334_c001/c002`, `T3_keyboard`, 2-staff) + `1` SBB (`PPN833525425_c008`, `T5_vocal_ensemble`, 3-staff), all `19c` |
| `GOLD_AUTO_ALIGNED` *(pre-engraved)* | `1` | `ia_imslp_imslp-romances-op94-schumann-robert_p0000.jpg` (`gold_dp_bekern_ranked_v1`, `pre_engraved`) |
| `WEAK_METADATA_ONLY` *(downloaded, unaligned)* | `91` | `10` Wave 2 `19c` works (`9` ÖNB, `1` SBB) paired with `.mxl` in `D:\tmp\imslp_mss_gold_w2\paired_manifest.jsonl` |
| `RAW_UNFILTERED` *(crosswalk pointers only)* | `2,265` works | `2,773` allowlisted upstream PD MSS URLs in `D:\tmp\imslp_ppn_crosswalk\imslp_mss_full_allowlisted.jsonl` |

## Known Quality Caveats
- **Strict DP Gate Attrition:** In Wave 1 (`imslp_sbb_wien_gold1`), `221` of `279` canvases failed staff-count parity and ~`45` failed DP decoy/correlation thresholds (`tier1_decoy_fail`, `tier2_low_staff_r < 0.22`, `tier3_low_sys_score < 0.25`), confirming that strict gates successfully prevent misaligned pages from entering `real_hw_gold`.
- **Live Upstream Host Caveats (`summary.json`):** `SBB`, `BSB`, `SLUB`, and `SibleyScan` verified `HTTP 200` + `PDM-1.0`; `CBNPolona` hit a local SSL cert chain error on Windows Python, and `BDH` (`bdh-rd.bne.es`) returned `HTTP 403 Forbidden`.
- **Eval Isolation:** `16` (Phase 1) + `15` (Phase 2) eval-blocklist works were hard-excluded before download; `0` eval overlap in promoted pages.
