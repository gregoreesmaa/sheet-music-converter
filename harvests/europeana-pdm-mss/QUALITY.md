# Quality — `europeana-pdm-mss`

**Quality Enum:** `RAW_UNFILTERED`

## Verification & QA Notes
- **Resolution & Color:** Strictly enforced `mode == "RGB"`, `min(w, h) >= 500`, `max(w, h) >= 800`, and grayscale `std >= 12.0` (blank-page rejection). Wroclaw (`glam.uni.wroc.pl`) and Leiden (`iiif.universiteitleiden.nl`) IIIF images were requested at `2000px` width (e.g., `2000×2609`, `2000×2305`, `500–750 KB` RGB JPEG).
- **Known Noise / Failure Modes:**
  - Metadata-filtered archival scans may still include occasional title pages, bindings, or non-notation front matter. Run `neg_control_gate` / staff-detector filtering before RLVR or consensus pseudo-labeling.
  - `Liszt Ferenc Memorial Museum` (`mandadb.hu`) timed out on direct `webimage` requests and primarily exposes multi-page PDFs via `edmIsShownBy`.
- **Eval-Overlap Verification:** Checked every downloaded image against `OMR-NorthStar v0.3` (`261` pages) and `Vault-60` (`60` pages) by exact `sha256`, 64-bit `dHash` (Hamming distance `<= 6`), `work_id`, and `url`. **`0` overlaps detected.**
- **`audit_hw_variance.py` Status:** Pending full training-manifest merge after Kaggle `2×T4` consensus pseudo-labeling.
