# Pointers — `bnf-gallica`

## Quarantined Local Artifacts (Outside Git — Do Not Train)
- `D:\tmp\debussy-omr\.QUARANTINED_NO_TRAIN.json` — quarantine attestation (`LegalAudit-08`)
- `D:\tmp\debussy-omr\train_pages\manifest.json` — `33` train works, `94` full pages (`89` portrait / `5` landscape), `4` excluded eval works
- `D:\tmp\real-hw-train-debussy\.QUARANTINED_NO_TRAIN.json` — quarantine attestation (`LegalAudit-08`)
- `D:\tmp\real-hw-train-debussy\split_manifest.json` — `33` train works, `440` system PNGs (`renders/`) & `440` bekern targets (`targets/`), `173` `hybrid_staff_rows`

## Repo Policy, Audits & Hard-Block Enforcers
- [docs/DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md#L56) — Quarantine Register entry (`debussy-omr`, `gallica`, `bnf.fr`, `btv1b`, `12148_btv1b`)
- [VARIANCE.md](file:///c:/Users/grego/projects/sheet-music-converter/VARIANCE.md#L287) — `v5` hard quarantine list
- [RISKS.md](file:///c:/Users/grego/projects/sheet-music-converter/RISKS.md#L12-L27) — Commit `44e3c2e` purge & `R1` pre-`iter19` warm-start lineage tracking
- [tmp-train/mvd/audit_hw_variance.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/audit_hw_variance.py#L237-L257) — `[P0]` quarantine regex/substring gate
- [tmp-train/mvd/build_commercial_clean_manifest.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/build_commercial_clean_manifest.py#L49) — `bnf_gallica_nc` exclusion filter
- [tmp-train/mvd/pull_corpus100k.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/pull_corpus100k.py#L1569-L1596) — default quarantine guard
- [tmp-train/mvd/harvest_21c_contemporary.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_21c_contemporary.py#L687) — `HARD_BLOCKED_GALLICA` registry
- [progress.md](file:///c:/Users/grego/projects/sheet-music-converter/progress.md#L2733-L2740) — Debussy split & 5 commercial-safe PDM 1.0 replacement holdouts
