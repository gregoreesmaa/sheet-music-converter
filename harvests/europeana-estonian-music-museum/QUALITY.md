# Quality — `europeana-estonian-music-museum`

**Quality Enum:** `RAW_UNFILTERED`

## Verification & QA Notes
- **Resolution & Color:** Strictly enforced `mode == "RGB"`, `min(w, h) >= 450`, `max(w, h) >= 750`, and grayscale `std >= 12.0`. Note that `muis.ee/digitaalhoidla/api/meedia/originaal` serves public web-resolution RGB JPEGs typically around `~600×800` (`~150–250 KB`) — well suited for low-DPI / mid-DPI real-HW variance buckets (`VARIANCE.md v5`), RLVR, and consensus pseudo-labeling.
- **Known Noise / Failure Modes:**
  - Museum records tagged with broad `music` / `noodikogu` keywords can still include title pages, covers, or archival envelopes; run `neg_control_gate` / staff-detector filtering before RLVR or pseudo-labeling.
  - `muis.ee` throttles high concurrency (`16` threads yielded `~31%` hit rate); future streaming passes should use `4–6` workers with exponential backoff.
- **Eval-Overlap Verification:** Checked every image against `OMR-NorthStar v0.3` (`261` pages) and `Vault-60` (`60` pages) by exact `sha256`, 64-bit `dHash` (Hamming `<= 6`), `work_id`, and `url`. `1` dHash near-duplicate (`5051416d61414541`) was automatically caught and rejected; **`0` overlaps in final manifest.**
- **`audit_hw_variance.py` Status:** Pending full training-manifest merge after consensus pseudo-labeling.
