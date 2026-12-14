# Result — `cvc-muscima`

- **Outcome Enum:** `QUARANTINED_LICENSE`

## Measured Inventory Summary

| Stage / Location | Upstream Scope | Local Disk (`2026-12-14`) | Active Commercial Training (`iter10–iter29+`) |
|---|---|---|---:|
| Upstream CVC-MUSCIMA (base / distorted) | `50` writers × `20` pages = `1,000` base pages (`20,000` distorted images) | `0` files (`D:\tmp\corpus10x-NC\cvc-muscima` `~880 MB` staged `2026-11-18`, later removed) | `0` |
| Derived MUSCIMA++ (`140` pages, symbol graphs) | `140` annotated pages (inherits CVC-MUSCIMA `CC-BY-NC` images) | `0` files (never downloaded) | `0` |

## Why `QUARANTINED_LICENSE`
CVC-MUSCIMA images are licensed **`CC-BY-NC`** (and MUSCIMA++ under **`CC-BY-NC-SA 4.0`**), prohibiting commercial use and commercial model training. Quarantined since initial discovery (`2026-11-18`) and enforced as a `[P0]` CI hard-block in `tmp-train/mvd/audit_hw_variance.py --strict`.
