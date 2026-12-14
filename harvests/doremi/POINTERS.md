# Pointers — `doremi`

## Local Disk Status
- Never downloaded (`0` files on disk).

## Repo Policy, Audits & Hard-Block Enforcers
- [docs/DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md#L58) — Quarantine Register entry (`DoReMi` — unlicensed / unclear upstream redistribution rights)
- [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md#L173) — External pre-engraved quota note (`DoReMi` quarantined until explicit dataset license exists)
- [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md#L287) — `v5` hard quarantine list
- [RISKS.md](file:///c:/Users/grego/projects/sheet-music-converter/RISKS.md#L14) — Commercial-clean allowlist enforcement
- [tmp-train/mvd/audit_hw_variance.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/audit_hw_variance.py#L246-L261) — `[P0]` quarantine gate (`"doremi"`)
- [tmp-train/mvd/harvest_real_hw_20c21c_boost.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_real_hw_20c21c_boost.py#L94) — Hard-block list (`"doremi"`)
- [tmp-train/mvd/prepare_pre_engraved_l8_pool.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/prepare_pre_engraved_l8_pool.py#L7) — Pre-engraved pool exclusion
- *(Unrelated algorithm — do not confuse: `tmp-train/mvd/online_doremi_sampler.py`, `experiments/2026-12-04T16-20-exp-m1-val-doremi-sampling/`, `experiments/2026-12-14T04-29-exp-hpo-02-training-hpo-and-doremi/`.)*
