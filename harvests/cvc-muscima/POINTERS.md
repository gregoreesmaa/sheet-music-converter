# Pointers — `cvc-muscima`

## Local Disk Status
- Historical staging path `D:\tmp\corpus10x-NC\cvc-muscima` (`~880 MB`, `LICENSE.NC`, staged `2026-11-18`) is no longer present on disk (`0` files).

## Repo Policy, Audits & Hard-Block Enforcers
- [docs/DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md#L55) — Quarantine Register entry (`cvc-muscima`, `corpus10x-nc`)
- [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md#L287) — `v5` hard quarantine list
- [RISKS.md](file:///c:/Users/grego/projects/sheet-music-converter/RISKS.md#L14) — Commercial-clean allowlist enforcement
- [docs/superpowers/specs/2026-11-18-corpus-10x-design.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/superpowers/specs/2026-11-18-corpus-10x-design.md#L35-L86) — Approach A decision keeping CVC-MUSCIMA/HOMUS out
- [tmp-train/mvd/audit_hw_variance.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/audit_hw_variance.py#L235-L251) — `[P0]` quarantine gate
- [tmp-train/mvd/build_commercial_clean_manifest.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_commercial_clean_manifest.py#L51) — `cvc_muscima_nc` exclusion filter
- [tmp-train/mvd/harvest_21c_contemporary.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_21c_contemporary.py#L62-L684) — `HARD_BLOCKED_NC` registry
- [progress.md](file:///c:/Users/grego/projects/sheet-music-converter/progress.md#L2529-L2690) — Staging quarantine (`2026-11-18`), audit (`2026-11-19`), and real-HW rejection
