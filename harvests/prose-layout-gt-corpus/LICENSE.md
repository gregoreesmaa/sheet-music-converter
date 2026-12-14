# License — `prose-layout-gt-corpus`

## Commercial-Clean Legal Posture (`VARIANCE.md §6.1` & `DATA_PROVENANCE_AND_LEGALITY.md`)
- **Base Score & Negative-Control Lineage:** Derived strictly from commercial-clean rows in `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`PDMX` `CC0-1.0`, `OpenScore` `CC0-1.0` with EU-copyrighted lyricists blocked, `Mutopia` `PDM`/`CC0`, `hw-score-sim` `CC0`/`CC-BY-4.0`, `neg-controls-v3` `CC0-1.0`). Zero `DoReMi`, `cvc-muscima`, `openewld` post-1950, or `©` scores.
- **Composited Prose & Fonts:** `100%` synthetic/public-domain musical text banks (`_TEXT_BANK` in `build_prose_layout_gt_manifest.py`) rendered exclusively with vetted OFL/permissive fonts from the `Font10x` font zoo.

## Measured License Breakdown (`4,877` Total Rows = `4,438` Train + `439` Val)
- **Train (`4,438` rows):**
  - `CC0-1.0` (`3,872`) + `CC0 1.0` (`333`): **`4,205`** (`94.75%`)
  - `PDM 1.0` (`68`) + `PDM-1.0` (`43`) + `Public Domain` (`32`): **`143`** (`3.22%`)
  - `CC-BY-4.0` (`66`) + `CC-BY 4.0` (`15`) + `CC-BY (3.0)` (`6`) + `CC-BY (2.5)` (`1`): **`88`** (`1.98%`, attributions tracked in `THIRD_PARTY_NOTICES.md`)
  - `MIT`: **`2`** (`0.05%`)
- **Held-Out Val (`439` rows):**
  - `CC0-1.0` (`384`) + `CC0 1.0` (`35`): **`419`** (`95.44%`)
  - `PDM 1.0` (`11`) + `PDM-1.0` (`5`) + `Public Domain` (`1`): **`17`** (`3.87%`)
  - `CC-BY-4.0` (`2`) + `CC-BY (3.0)` (`1`): **`3`** (`0.68%`)
- **Combined (`4,877` rows):** **`4,624` (`94.81%`) `CC0`**, `160` (`3.28%`) `PD/PDM`, `91` (`1.87%`) `CC-BY`, `2` (`0.04%`) `MIT`, **`0` unknown/disallowed/NC rows**.
- **Provenance Tier:** `synthetic_composited_on_commercial_clean` (`cc0_symbolic` / `pdm` / `cc_by_symbolic` base pages).
