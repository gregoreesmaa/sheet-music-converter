# QUALITY — `ub-frankfurt` (UB Frankfurt)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY`
- **Sanity Filter:** Every retained page passed `check_music_page_sanity` (`>= 2` staves, `>= 2` barlines, `>= 1.2%` non-staff ink); mean `4.6` staves and `55.2` barlines per page.
- **Known Metadata Note:** Visual Library IIIF manifests omit structured year fields on some records (`era=unknown` on 43/43 rows); parse `titleinfo` date metadata before promoting into `VARIANCE.md v5` supervised manifests (`era=unknown <= 5%` gate).
- **Eval Overlap Verification:** `0` leakage verified against `310` eval SHA-256 hashes (`Vault-60`, `OMR-NorthStar v0.3`, `suite31_hw`, `gate20`) and `210,222` existing mega-corpus SHAs.
