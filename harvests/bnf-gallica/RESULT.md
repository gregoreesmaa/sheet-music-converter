# Result — `bnf-gallica`

- **Outcome Enum:** `QUARANTINED_LICENSE`

## Measured Inventory Summary

| Artifact / Split | Works | Pages / Systems | Disk Status | Active Commercial Training (`iter19–iter29+`) |
|---|---:|---:|---|---:|
| `HugoSchtr/debussy-omr-fullpage-lvl` (`D:\tmp\debussy-omr\train_pages\`) | `33` | `94` full pages (`89` portrait, `5` landscape) | Quarantined on disk (`.QUARANTINED_NO_TRAIN.json`) | `0` |
| `HugoSchtr/debussy-omr-system-lvl` (`D:\tmp\real-hw-train-debussy\`) | `33` | `440` PNG/bekern systems (`455` total, `1` rescued, `15` skipped, `173` `hybrid_staff_rows`) | Quarantined on disk (`.QUARANTINED_NO_TRAIN.json`) | `0` |
| Held-out internal eval works (`12148_btv1b{100760232,10076394j,52500675r,55000830z}`) | `4` | `8` pages | Internal eval only (`OMR-NorthStar` / legacy `suite31_hw`; excluded from redistribution) | `0` |
| Legacy `iter14_base` historical shards (`iter14–iter16`) | `<=33` | `80` pages | Superseded; lineage tracked in `RISKS.md` `R1` | `0` (in `iter19–iter29+`) |

## Why `QUARANTINED_LICENSE`
BnF Gallica (`gallica.bnf.fr`) Terms of Service prohibit commercial reuse of digitized manuscript images without a separate commercial license from BnF. All `gallica` / `bnf.fr` / `btv1b` / `debussy-omr` assets are hard-blocked as `[P0]` CI violations in `tmp-train/mvd/audit_hw_variance.py --strict` and permanently excluded from commercial training manifests.
