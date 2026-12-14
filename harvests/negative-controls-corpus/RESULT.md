# Result — `negative-controls-corpus`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured On-Disk & Manifest Inventory

| Sub-Pool / Manifest | Rows on Disk | Rows in `v5` (`58,352`) | Clean / Photo | Generator | Status |
|---|---:|---:|---|---|---|
| **`neg-controls-v3`** (`D:\tmp\neg-controls-v3\manifest.jsonl`) | **`1,000`** | **`1,005`** *(incl. 5 in `variance_boost_1200`)* | `500 / 500` (`50/50`) | `neg_controls_v3@3.0` | **ACTIVE IN `v5` SFT** |
| **`chord_lyric_hard_200`** (`D:\tmp\neg-controls-v3\chord_lyric_hard_200\`) | **`200`** | **`200`** | `100 / 100` (`50/50`) | `chord-lyric-nc@1.0` | **ACTIVE IN `v5` SFT** |
| **`program_notes_hard_200`** (`D:\tmp\neg-controls-v3\program_notes_hard_200\`) | **`200`** | **`200`** | `100 / 100` (`50/50`) | `program-notes-nc@1.0` | **ACTIVE IN `v5` SFT** |
| **`neg-controls-iter14`** (`D:\tmp\neg-controls-iter14\manifest.jsonl`) | **`250`** | **`250`** | `250 / 0` (legacy) | legacy `iter14` | **ACTIVE IN `v5` SFT** |
| **`rerender_full_v1_neg_control`** (`phase1_printed_10k/pages`) | `400` *(on HF)* | **`54`** | `31 / 28` *(incl. 5 v3)* | `neg_control@1.0` | **ACTIVE IN `v5` SFT** |
| **Total Certified `v5` Slice** | **`1,650` local + HF** | **`1,709` (`2.93%`)** | **`981 / 728` (`57.4% / 42.6%`)** | — | **`0` missing files** |

## Certified `v5` Slice Breakdown (`1,709` rows)
- **Domain / Schema:** `domain="neg_control"` (`1,709`), `bekerns=[]` (`1,709`), `layer_mask=15` (`1,709`).
- **Category & Subtype (`1,005` v3-tagged rows):**
  - `hard_confounder`: **`362`** (`36.02%`) — `chord_lyric_sheet` (`92`), `notebook_grid` (`90`), `unreadable_glare_blur` (`90`), `table_diagram_chart` (`90`).
  - `blank_staves`: **`323`** (`32.14%`) — `blank_staves_printed` (`162`), `blank_staves_hand_ruled` (`161`).
  - `prose_text`: **`320`** (`31.84%`) — `program_notes` (`107`), `title_page` (`107`), `multilingual_text` (`106`).
  - *(Plus `200` `chord_lyric_hard_200`, `200` `program_notes_hard_200`, `250` legacy `iter14`, and `54` `rerender_full_v1` rows without `neg_category` tags.)*
- **Era Breakdown:** `20c_21c`: **`737`** (`43.12%`) · `19c`: **`268`** (`15.68%`) · `unknown`: **`454`** (`26.57%`) · `None` (legacy `iter14`): **`250`** (`14.63%`).
- **Orientation:** `portrait`: **`978`** · `landscape`: **`481`** (`32.97%` of `1,459` labeled rows) · `None` (legacy `iter14`): `250`.
- **Width Buckets:** `<1200`: `525` (`30.72%`) · `1200–1549`: `461` (`26.97%`) · `1550–1999`: `478` (`27.97%`) · `>=2000`: `245` (`14.34%`).

## Why `PARTIAL_ACTIVE`
All `1,709` rows (`2.93%` of `v5`) are actively promoted and lock **`24 / 24` (`0.0%` NMHR) PASS** on `OMR-NorthStar v0.3`, while the procedural pipeline remains extensible for future hard confounders (e.g., `tacet_sheet` pages) and metadata backfill (`era`/`orientation`/photo parity on the `250` legacy `iter14` and `454` `era="unknown"` rows).
