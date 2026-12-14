# Progress — `cvc-muscima`

- **2026-11-18 (`10x` Corpus Design & Collection):**
  - `docs/superpowers/specs/2026-11-18-corpus-10x-design.md` approved **Approach A** (zero `NC-SA` data in the main training mix; `CVC-MUSCIMA`/`HOMUS` kept out).
  - Collector staged the `~880 MB` CVC-MUSCIMA archive into the non-commercial quarantine directory `D:\tmp\corpus10x-NC\cvc-muscima` with a `LICENSE.NC` marker (`progress.md` L2529–L2530).
- **2026-11-19 (New-Data Use Audit):**
  - Verified NC quarantine intact (`corpus10x-NC/norbeck` + `cvc-muscima`), `0` CVC-MUSCIMA rows in any training pipeline (`progress.md` L2563).
- **2026-11-26 – 2026-12-14 (Hard-Block & Disk Cleanup):**
  - Rejected again during real-HW suite assembly (`progress.md` L2690: `cvc-muscima rejected (CC-BY-NC-SA 4.0)`).
  - Hard-blocked as `[P0]` in `tmp-train/mvd/audit_hw_variance.py`, `build_commercial_clean_manifest.py`, `harvest_21c_contemporary.py` (`HARD_BLOCKED_NC`), and `harvest_real_hw_20c21c_boost.py`.
  - `D:\tmp\corpus10x-NC\cvc-muscima` was subsequently removed from `D:\tmp` (`0` files currently on disk); **`0` rows** across all historical and active training manifests (`iter10–iter29+`).
