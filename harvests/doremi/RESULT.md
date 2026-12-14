# Result — `doremi`

- **Outcome Enum:** `QUARANTINED_LICENSE`

## Measured Inventory Summary

| Stage / Location | Upstream Scope | Local Disk (`2026-12-14`) | Active Commercial Training (`iter10–iter29+`) |
|---|---|---|---:|
| Steinberg `DoReMi` dataset | Dorico-engraved OMR scores (MusicXML/MEI/OMR metadata) | `0` files (never downloaded) | `0` |

## Why `QUARANTINED_LICENSE`
The upstream `DoReMi` dataset lacks an explicit permissive dataset `LICENSE` and has unclear upstream redistribution and commercial-training rights (`docs/DATA_PROVENANCE_AND_LEGALITY.md` L58; `VARIANCE.md` L173, L287). It is hard-blocked as a `[P0]` CI violation in `tmp-train/mvd/audit_hw_variance.py --strict` and replaced by PDF `/Creator`/`/Producer`-verified `PD`/`CC0`/`CC-BY` Dorico/Sibelius/Finale/Capella scores.
