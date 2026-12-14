# License — `openewld`

- **Commercial Training Allowed:** **NO (`QUARANTINED_LICENSE` — Conditional `[P0]` Hard-Block)**
- **Upstream Claim:** `MIT` repository license (`OpenEWLD-master/LICENSE`) + README statement claiming public-domain-only scores (Zenodo DOI `10.5281/zenodo.4332855`, `federicosimonetta.eu.org`).
- **Controlling Legal Risk:** **US-PD-Only ≠ EU `life+70` Public Domain.** Many 20th-century jazz/pop standards in OpenEWLD entered the US public domain (e.g., pre-1928 publication or non-renewal) while their composer and/or lyricist died **after `1950`**, meaning they remain protected under EU/UK `life+70` copyright law (`docs/DATA_PROVENANCE_AND_LEGALITY.md` §2 & §3.2).
- **Quarantine Policy:** Hard-blocked in `tmp-train/mvd/audit_hw_variance.py` (`_OPENEWLD_RE`, L1651–L1685) and `pull_corpus100k.py` (L1404–L1413) unless **BOTH `composer_death_year <= 1950` AND `lyricist_death_year <= 1950`** are verified and recorded per work.
- **Path to Unblock (Optional Subset Only):** Run a per-work composer + lyricist death-year verification audit (MusicBrainz/Wikidata/VIAF) over the `502` lead sheets and admit **only** the verified `composer_death_year <= 1950` AND `lyricist_death_year <= 1950` subset with full 14-field legal chain-of-custody metadata (`docs/DATA_PROVENANCE_AND_LEGALITY.md` §4).
