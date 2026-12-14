# Progress — `prose-layout-gt-corpus`

## Build & Training Milestones
1. **Schema, Extraction & Unit Tests (`2026-12-13..14`):**
   - Implemented `tmp-train/mvd/prose_layout_gt.py` (`extract_prose_gt_boxes`, `map_raw_tag_to_prose_class`, `snap_orientation_deg`), `tmp-train/mvd/prose_layout_head.py` (`98,962`-param detached `ProseLayoutHead` on `p3.detach()`), and `tmp-train/mvd/build_prose_layout_gt_manifest.py` with full unit test coverage (`test_build_prose_layout_gt_manifest.py`, `test_prose_layout_head.py`, `test_prose_onnx_export.py`).
2. **Certified `v5` Manifest & Image Build (`2026-12-13`):**
   - Built **`4,438`** train rows (`D:\tmp\prose_layout_gt_v5.jsonl`, **`15,965`** boxes, `2,933` unique pieces) and **`439`** held-out val rows (`D:\tmp\prose_layout_gt_val.jsonl`, **`1,583`** boxes, `312` unique pieces, **`0` piece-key overlap**).
   - Generated **`3,500`** composited/rotated page images on `D:\tmp\prose_layout_gt_v5_imgs\` (`0` missing images across all `4,877` train+val rows).
3. **Initial Detached `ProseLayoutHead` Run (`Task 4`, `2026-12-14`, Local RTX 4080 SUPER, `0 CU`):**
   - Trained initial `2,500`-step detached run (`--train-prose-head-only`) saved to `D:\tmp\prose_layout_head_v3_140m\` (`uni_omr_v2_ema_best.pt`, `train_log.json`).
   - Measured val results on `439` held-out pages (`1,583` boxes):
     - **`pn->comp = 0 / 174` (`0.00%`)** — zero page-number-to-composer confusion.
     - **`orient = 97.0%–98.1%`** — clears orientation accuracy target.
     - **`class-agn Recall@0.5 = 0.7126`** — below the `>= 0.96` release gate (head-only frozen backbone capacity limit).
4. **Scheduled Next Steps (`Task 4` Refresh & `EXP-D31`):**
   - Capped/joint `ProseLayoutHead` refresh scheduled inside the flagship `UniOMR-144M` run to push `class-agn Recall@0.5` from `0.7126` to **`>= 0.96`**.
   - Upcoming `EXP-D31` Kaggle 5-way CPU wave will emit additional native 11-class `ProseLayoutHead` GT boxes across dense `T6` / jazz / modern sheets.
