# Quality — Digital Commonwealth (`digital-commonwealth`)

- **Quality Enum:** `UNLABELED_MUSIC_ONLY` *(1,011 rows passed visual music-only pruning in `manifest_all_fleets_music_only.jsonl`; 0 labeled/GOLD rows; 0 JPEGs currently on disk)*

## Work-Level Content Audit (`10` works, `1,040` raw pages)
| Work ID | Pages | Era Tag | Title / Composer | CMN Relevance |
|---|---:|---|---|---|
| `commonwealth:hd771509q` | `139` | `<=18c` | *Profession ritual and Benedictine rule for nuns* | Medieval/liturgical (non-CMN / neumes) |
| `commonwealth:cj82t6395` | `139` | `<=18c` | *Responsorium* (Prudentius, 348–) | Medieval/liturgical (non-CMN / neumes) |
| `commonwealth:pr76p1240` | `139` | `<=18c` | *Passionarium omnes quatuor passiones* (Enluminures) | Medieval/liturgical (non-CMN / neumes) |
| `commonwealth:5d86x3946` | `139` | `unknown` | *Prayerbook* (Loredo y Trelles, Emilio) | Liturgical/text prayerbook |
| `commonwealth:7940h768z` | `137` | `<=18c` | *Offices of the Mother of God* | Medieval/liturgical |
| `commonwealth:x633p589z` | `72` | `<=18c` | *Prayerbook* (Antiquarian Books of Boston) | Liturgical/text prayerbook |
| `commonwealth:dj534v123` | `137` | `<=18c` | *Il finto cieco* (Giuseppe Gazzaniga, 1743–1818) | 18c Italian opera CMN manuscript |
| `commonwealth:p267gf528` | `135` | `<=18c` | *Il finto cieco* (Giuseppe Gazzaniga, 1743–1818) | 18c Italian opera CMN manuscript |
| `commonwealth:dj52zm87q` | `2` | `<=18c` | *Beginning of duet from opera "The sacrifice"* (F. S. Converse, 1871–1940) | 20c CMN autograph (era mis-tagged `<=18c`) |
| `commonwealth:pv63g4205` | `1` | `19c` | *Seek first the kingdom-- words and music notation in envelope* | 19c CMN manuscript |

## Known Quality Caveats
- **Heavy Liturgical/Non-CMN Skew:** `765 / 1,040` pages (`73.6%`) are medieval/liturgical books or prayerbooks; only `275` pages (`26.4%`) are genuine CMN scores (`272` pages of Gazzaniga's 18c opera *Il finto cieco* + `3` 19c/20c pages).
- **Era Mis-Tagging:** `commonwealth:dj52zm87q` (F. S. Converse, 1871–1940) was tagged `<=18c` instead of `20c_21c`.
- **Missing On-Disk Files:** All `1,040` image paths in `manifest_fleet_05_reassigned.jsonl` currently return `FileNotFoundError` (`0 / 1,040` exist on disk).
