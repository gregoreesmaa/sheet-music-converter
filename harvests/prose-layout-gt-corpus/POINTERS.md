# Pointers — `prose-layout-gt-corpus`

## Local Disk Artifacts (`D:\tmp\`)
- **Train Manifest (`4,438` rows, `15,965` boxes):** `D:\tmp\prose_layout_gt_v5.jsonl`
- **Held-Out Val Manifest (`439` rows, `1,583` boxes):** `D:\tmp\prose_layout_gt_val.jsonl`
- **Composited & Rotated Page Images (`3,500` files):** `D:\tmp\prose_layout_gt_v5_imgs\`
- **Source Score & NC Manifests Referenced:**
  - `D:\tmp\uni_fullpage_v3_140m_v5.jsonl`
  - `D:\tmp\iter25_v4_waves\font10x_overnight_7k\clean_pages\`
  - `D:\tmp\rerender_full\phase1_printed_10k\pages\`
  - `D:\tmp\neg-controls-v3\pages\`
- **Initial `Task 4` `ProseLayoutHead` Checkpoints & Logs:**
  - `D:\tmp\prose_layout_head_v3_140m\uni_omr_v2_ema_best.pt`
  - `D:\tmp\prose_layout_head_v3_140m\uni_omr_v2_best.pt`
  - `D:\tmp\prose_layout_head_v3_140m\train_log.json`

## Repo Scripts, Model Code & Tests
- **Manifest Builder:** `tmp-train/mvd/build_prose_layout_gt_manifest.py`
- **GT Extraction & Label Mapping:** `tmp-train/mvd/prose_layout_gt.py`
- **Detached 11-Class Head (`98,962` params):** `tmp-train/mvd/prose_layout_head.py`
- **Unit & ONNX Export Tests:**
  - `tmp-train/mvd/test_build_prose_layout_gt_manifest.py`
  - `tmp-train/mvd/test_prose_layout_head.py`
  - `tmp-train/mvd/test_prose_onnx_export.py`
- **Architecture Spec & Plan:**
  - `docs/superpowers/specs/2026-12-13-practical-edge-omr-library-design.md` (Final v14 — `ProseLayoutHead` & `ocr_regions[]`)
  - `docs/superpowers/plans/2026-12-13-practical-edge-omr-library-plan.md` (`Task 4` / `Phase 2.1`)
