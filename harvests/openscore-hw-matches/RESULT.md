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
Only **`10` of `367` (`2.7%`)** downloaded OpenScore handwritten pages (and **`0` of `376`** sibling Bach/Chopin pages) have been promoted into `uni_fullpage_v3_140m_v5.jsonl`. The remaining **`~357` OpenScore pages (`~733` including Bach/Chopin)** are already on disk with `100%` `PDM-1.0` × `CC0-1.0` work-level `bekern` ground truth, but are **blocked on single-page `[m_start, m_end)` forced alignment & `<sys>` slicing** (model-guided or improved multi-staff DP alignment per `.agents/skills/hw-gold-harvest/SKILL.md`).
