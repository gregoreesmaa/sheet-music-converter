# QUALITY — `nifc-polish-hw`

**Quality Enum:** `GOLD_VERIFIED` *(primary active corpus: `347` eyeball-verified diplomatic `real_hw_gold` + `331` `pre_engraved` pages; plus `+55` `GOLD_AUTO_ALIGNED` Kaggle T4 partbook pages, `943` `UNLABELED_MUSIC_ONLY` Stage-1 pages, `25,970` staged partbook pages awaiting alignment, and `3,223` `SYNTHETIC_EXACT` `hw_sim`/`synth_hw` pages rendered from NIFC symbolic XML)*

## Breakdown by Quality Tier
| Tier | Enum | Count | Era Distribution | Verification |
|---|---|---:|---|---|
| Eyeball-verified diplomatic full-score GOLD (`nifc_all_clean_gold_65_35.jsonl`) | `GOLD_VERIFIED` | `347` (`319` works) | `291` `19c`, `56` `20c_21c` | Diplomatic `!!LO:PB`/`!!LO:LB` parity + Verovio side-by-side QA sheets (`qa_part1..3.jpg`); `501 → 347` after rejecting misaligned/spread artifacts; `65.4%` photo |
| Active `v5` `real_hw_gold` rows | `GOLD_VERIFIED` | `350` | `287` `19c`, `63` `20c_21c` | `audit_hw_variance.py --strict --v5-10d` `EXIT 0`; `0` OOV `bekern-full`; `bekern-decode rc=0` |
| Active `v5` `pre_engraved` rows (`nifc_engraved_wave1` + `exp_u01` + `megacorpus`) | `GOLD_VERIFIED` | `362` | `276` `20c_21c`, `86` `19c` | `327` `nifc_engraved_wave1` (`qa_sheet.png`) + `17` `exp_u01` + `8` `megacorpus` + `10` Polona/Chopin/wave5 |
| Kaggle `2×T4` partbook GOLD (`omr-hw-gold-align-nifc-pb-t4`) | `GOLD_AUTO_ALIGNED` | `55` | `19c`–`20c` | FP16 teacher (`iter27_s2 6k`) + DP/TF refinement (`246` bekern files); pending local eyeball QA before manifest merge |
| Stage-1 unlabeled `/rekopisy/` (`D:\tmp\unlabeled-10k-real\nifc_hw`) | `UNLABELED_MUSIC_ONLY` | `943` (`150` works) | `16c`–`19c` | Blank/cover filtered; `184` portrait / `759` landscape |
| Staged standalone partbooks (`D:\tmp\nifc_partbooks_staged`) | `UNLABELED_MUSIC_ONLY` | `25,970` (`1,158` works) | `19c`–`20c` | Paired with `13,891` part XMLs; awaiting GPU page-to-part alignment |
| Synthetic HW rendered from NIFC symbolic XML in `v5` | `SYNTHETIC_EXACT` | `3,223` | `1,891` `20c_21c`, `924` `19c`, `408` `<=18c` | `2,757` `hw_sim` + `466` `synth_hw` via `hw-score-sim` |

## Notes
- Standalone `nifc_wave1..3` manifests individually failed `VARIANCE.md v4` `20c_21c` floor (`15.7%–22.6% < 35%`) and composer cap when audited alone, but pass `audit_hw_variance.py --strict --v5-10d` `EXIT 0` when combined into the full `58,352`-row `v5` corpus.
- Zero evaluation overlap against `OMR-NorthStar v0.3`, `Vault-60`, `suite31_hw`, and `gate20`.
