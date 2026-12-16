# Result — OpenScore & Sibling PDM Handwritten Matches (`openscore-hw-matches`)

- **Outcome Enum:** `BLOCKED_ALIGNMENT`

## Summary Numbers
| Sub-Corpus | Works Matched | Downloaded Full Pages | Orientation (P / L) | Active in `v3_140m_v5.jsonl` |
|---|---:|---:|---|---:|
| OpenScore Lieder (`D:\tmp\pdm-openscore-hw\`) | `53` (`48` train) | `271` (`252` train) | `87` P / `184` L | **`7`** (`real_hw_gold`) |
| OpenScore StringQuartets (`D:\tmp\pdm-openscore-sq-hw\`) | `8` | `96` | `60` P / `36` L | **`3`** (`real_hw_gold`) |
| **Subtotal — OpenScore HW Matches** | **`61`** | **`367`** | **`147` P / `220` L** | **`10`** (`real_hw_gold`) |
| Sibling: Bach Chorales + NIFC Chopin (`D:\tmp\pdm-bach-chopin-hw\`) | `48` (`30` Bach + `18` Chopin) | `376` (`240` + `136`) | `244` P / `132` L | `0` (unaligned) |
| Legacy Mozart SQ Strips (`D:\tmp\real-hw-train\`) | `4` | `36` strips (`12` clean + `24` deg) | system strips | `0` (legacy strip format) |
| **Combined Downloaded Pool** | **`109` full + `4` strip** | **`743` full + `36` strips** | **`391` P / `352` L** | **`10`** (`6` in `iter29`) |

## Bottleneck / Next Action
Only **`10` of `367` (`2.7%`)** downloaded OpenScore handwritten pages (and **`0` of `376`** sibling Bach/Chopin pages) are currently active in `uni_fullpage_v3_140m_v5.jsonl`. The **2026-12-16 full-pool CPU model-free run** (`D:\tmp\rism-gold-aligned-openscore-v2\manifest.jsonl`, `audit_hw_variance.py --strict --require-v3-schema --require-bekern-full` **PASS**, `0` eval overlap, `5/5` Rust `bekern2musicxml` compile pass) promoted **`5` strict `bekern-full` single-page GOLD rows** (`2` Mendelssohn SQ Op. 13 `T4_quartet_satb` + `3` 19c Lieder `T5_vocal_ensemble`, including **`+2` net-new** pages not yet in `v5`: `hensel-die-fruhen-graber-d-b/page_001` and `cornelius-auftrag-d-b/page_001`) out of `348` eligible pages (`188` `rej_staff_mismatch`, `159` `rej_verovio`). The remaining **`~343` unaligned OpenScore pages (`~719` including Bach/Chopin)** remain `BLOCKED_ALIGNMENT` under purely model-free opening-page DTW (due to interior pages without opening-page chain and 1-staff partbooks vs 4-staff full scores) and require either free Kaggle `2×T4` symbolic DP (`align_cached_hw_symbolic.py`) or single-staff partbook extraction.
