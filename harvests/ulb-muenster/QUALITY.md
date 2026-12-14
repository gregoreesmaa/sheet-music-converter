# QUALITY — `ulb-muenster` (ULB Münster)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY`
- **Sanity Filter:** Every retained page passed `check_music_page_sanity` (`>= 2` staves, `>= 2` barlines, `>= 1.2%` non-staff ink); mean `6.3` staves and `75.7` barlines per page.
- **Known Metadata Note:** Visual Library IIIF manifests omit structured year fields on some records (`era=unknown` on 10/10 rows); enrich year metadata from `titleinfo` before promoting into `VARIANCE.md v5` supervised manifests.
- **Eval Overlap Verification:** `0` leakage verified against `310` eval SHA-256 hashes (`Vault-60`, `OMR-NorthStar v0.3`, `suite31_hw`, `gate20`) and `210,222` existing mega-corpus SHAs.
