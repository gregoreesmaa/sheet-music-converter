# Result — `prose-layout-gt-corpus`

- **Outcome Enum:** `PARTIAL_ACTIVE`

## Measured On-Disk & Manifest Inventory

| Split / Artifact | Rows | Unique `prose_piece_key` | Total GT Boxes | Boxes / Page | Zero-Box NC Rows | Missing Images |
|---|---:|---:|---:|---:|---:|---:|
| **Train** (`D:\tmp\prose_layout_gt_v5.jsonl`) | **`4,438`** | `2,933` | **`15,965`** | `3.60` | `362` | **`0`** |
| **Held-Out Val** (`D:\tmp\prose_layout_gt_val.jsonl`) | **`439`** | `312` *(0 overlap)* | **`1,583`** | `3.61` | `38` | **`0`** |
| **Combined Corpus** | **`4,877`** | **`3,245`** | **`17,548`** | **`3.60`** | **`400`** | **`0`** |

## Strata Breakdown (`Train 4,438` / `Val 439`)
- `composited_prose_on_score`: **`2,360`** (`53.18%`) / **`230`** (`52.39%`)
- `real_musicxml_verified`: **`896`** (`20.19%`) / **`91`** (`20.73%`)
- `rotated_90deg`: **`412`** (`9.28%`) / **`38`** (`8.66%`)
- `rotated_270deg`: **`408`** (`9.19%`) / **`42`** (`9.57%`)
- `neg_control_empty`: **`362`** (`8.16%`) / **`38`** (`8.66%`)

## 11-Class & Orientation Box Breakdown (`15,965` Train / `1,583` Val)

| `PROSE_CLASSES` | Train Boxes | Val Boxes | Notes |
|---|---:|---:|---|
| `title` | `2,949` | `286` | Header / cover titles |
| `copyright_footer` | `2,187` | `233` | Bottom-margin copyright / publisher lines |
| `part_label` | `2,050` | `212` | Incl. `90°`/`270°` vertical margin labels |
| `composer` | `1,741` | `170` | Top-right / header composer attributions |
| `page_number` | `1,730` | `174` | `is_boilerplate=True` (`100%` of boilerplate) |
| `lyricist_arranger` | `1,240` | `128` | Top-left lyricist / arranger credits |
| `subtitle` | `1,128` | `112` | Subtitles / opus / instrumentation headers |
| `verbal_directive_comment` | `1,032` | `96` | Short directives (`"To Piccolo"`, `"D.S. al Coda"`) |
| `section_header` | `827` | `69` | Movement / act / section titles |
| `tempo_prose` | `578` | `57` | Verbal tempo & character prose |
| `lyric_block` | `503` | `46` | Standalone multi-line verse / stanza blocks |

- **Box Orientations:** Train `0°`: `11,830` (`74.10%`) · `90°`: `2,183` (`13.67%`) · `270°`: `1,952` (`12.23%`) | Val `0°`: `1,146` (`72.39%`) · `90°`: `219` (`13.83%`) · `270°`: `218` (`13.77%`).
- **Train Domains / Capture / Era:** `printed` `2,632` (`59.31%`), `hw_sim` `987` (`22.24%`), `neg_control` `362` (`8.16%`), `synth_hw` `281` (`6.33%`), `pre_engraved` `176` (`3.97%`) · `clean` `2,668` (`60.12%`) / `photo` `1,770` (`39.88%`) · `20c_21c` `3,087` (`69.56%`), `19c` `997` (`22.47%`), `<=18c` `354` (`7.98%`).

## Why `PARTIAL_ACTIVE`
All `4,877` train+val rows (`17,548` boxes) are built, verified, and actively used in `Task 4` (`pn->comp = 0/174`, `orient = 97.0–98.1%`), while a capped/joint `ProseLayoutHead` training refresh in `UniOMR-144M` (to raise `Recall@0.5` from `0.7126` to `>= 0.96`) and `EXP-D31` native box expansion remain queued.
