# License — `openscore-lieder`

## Upstream License & Legal Basis
- **SPDX Identifier:** `CC0-1.0` (**Creative Commons CC0 1.0 Universal** Public Domain Dedication).
- **Verification:** `LICENSE.txt` verified verbatim in both `D:\tmp\openscore-lieder\LICENSE.txt` and `data-gen/score-corpus/mscx-5000/OpenScore-Lieder/LICENSE.txt` (also declared `cc0-1.0` via GitHub API at commit `38c5db510224d9facdc4b08d741fc788cfb58ea8`).
- **Commercial Training Allowed:** **Yes (`true`)**, subject to dual-jurisdiction EU/US `life+70` lyricist verification below.
- **Provenance Tier:** `cc0_symbolic`.

## Measured License Breakdown (`v5` Non-HW Slice: `2,436` rows)
- `CC0-1.0`: **`2,436`** (`100.00%`)
- Unknown / Non-Commercial / Disallowed: **`0`** (`0.00%`)

## EU `life+70` Lyricist Compliance (`DATA_PROVENANCE_AND_LEGALITY.md §2`)
While OpenScore dedicates its transcriptions under `CC0-1.0`, underlying vocal texts (poems/lyrics) remain subject to EU `life+70` copyright until 70 years after the lyricist's death. Legal auditing identified **3 works whose lyricists died after 1950**; all 3 are permanently purged from training manifests and hard-blocked as `[P0]` CI violations in `tmp-train/mvd/audit_hw_variance.py`:

| Work ID | Lyricist / Poet | Death Year | EU PD Year | Status |
|---|---|---:|---:|---|
| `lc6245973` | Erich Jansen | 1968 | 2039 | **Purged & Hard-Blocked (`0` rows in `v5`)** |
| `lc6198815` | Bruce Blunt | 1957 | 2028 | **Purged & Hard-Blocked (`0` rows in `v5`)** |
| `lc6990723` | Jean Cocteau | 1963 | 2034 | **Purged & Hard-Blocked (`0` rows in `v5`)** |

## Offline Engraving Tool Boundary
External engravers (`MuseScore 4` GPL-3.0, `Verovio` LGPL-3.0-or-later, `LilyPond` GPL-3.0-or-later) are invoked strictly offline during synthetic image rendering and are never linked into or bundled with any shipping runtime or WASM artifact.
