# QUALITY — `nb-no` (Nasjonalbiblioteket Norway)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY`
- **Sanity Filter:** Every retained page passed `check_music_page_sanity` (`>= 2` staves, `>= 2` barlines, `>= 1.2%` non-staff ink); mean `5.6` staves and `75.8` vertical barline/stem hits per page.
- **Variance Audit (`audit_hw_variance.py`):** Pending full corpus merge; era split is `100%` `19c–20c` (`236` `19c`, `54` `20c`, `0` `<=18c`), directly helping `VARIANCE.md v5` `19c–21c >= 55%` floor.
- **Eval Overlap Verification:** `0` leakage verified against `310` eval SHA-256 hashes (`Vault-60`, `OMR-NorthStar v0.3`, `suite31_hw`, `gate20`), composer/work exclusion pairs, and `210,222` existing mega-corpus SHAs.
