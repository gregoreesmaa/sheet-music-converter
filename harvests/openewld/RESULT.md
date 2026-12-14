# Result — `openewld`

- **Outcome Enum:** `QUARANTINED_LICENSE`

## Measured Inventory Summary

| Artifact (`D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\`) | Count | Format / Notes | Active Commercial Training (`iter19–iter29+`) |
|---|---:|---|---:|
| Raw archive (`OpenEWLD.zip`) | `1` | Zenodo `10.5281/zenodo.4332855` | `0` |
| Source lead sheets (`scores/`) | `502` | `.mxl` compressed MusicXML | `0` |
| Extracted MusicXML (`musicxml/`) | `502` | `.musicxml` | `0` |
| Rendered pages (`renders/*.png`) | `671` | `musescore-batch` verified real engraving (`502/502` works) | `0` |
| Rendered vector/GT twins (`renders/*.{svg,json,musicxml}`) | `1,675` | `671` `.svg` + `502` `.json` + `502` `.musicxml` (`2,346` total files in `renders/`) | `0` |

## Why `QUARANTINED_LICENSE`
Although the upstream OpenEWLD repository is `MIT`-licensed and self-described as public domain, its PD filtering is **US-only** and includes 20th-century jazz standards whose composers or lyricists died after `1950`, creating **EU `life+70` territorial copyright risk**. Under `LegalAudit-08` and `VARIANCE.md v5`, the entire pool is quarantined (`D:\tmp\_QUARANTINE_DO_NOT_TRAIN\openewld\`) and hard-blocked as a `[P0]` violation unless both `composer_death_year <= 1950` and `lyricist_death_year <= 1950` are verified per work.
