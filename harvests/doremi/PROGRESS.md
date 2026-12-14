# Progress — `doremi`

- **2026-12 (License & Pre-Engraved Pool Audit):**
  - Audited upstream Steinberg `DoReMi` dataset for the `VARIANCE.md v5` external pre-engraved Dorico/Sibelius/Finale/Capella (`10%`) bucket (`VARIANCE.md` L173).
  - Found **no explicit dataset `LICENSE` file** and unclear upstream redistribution/commercial-training rights.
  - Added `"doremi"` to the `[P0]` hard-quarantine list in `docs/DATA_PROVENANCE_AND_LEGALITY.md` (L58), `VARIANCE.md` (L173, L287), `RISKS.md` (L14), `tmp-train/mvd/audit_hw_variance.py` (L246, L261), `harvest_real_hw_20c21c_boost.py` (L94), and `prepare_pre_engraved_l8_pool.py` (L7).
  - Note: `pull_corpus100k.py` (L1611, L1698) previously named a synthetic style slot `dorico_native_doremi`, which mapped solely to `("musescore", "Bravura")` (zero actual DoReMi dataset files were ever downloaded or ingested).
- **Current Status (`2026-12-14`):** Never downloaded (`0` files on disk), **`0` rows** in all historical and active training manifests (`iter10–iter29+`).
