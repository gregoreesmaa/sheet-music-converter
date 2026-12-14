# Goal — `lilypond-verovio-engravers`

## Objective
Diversify printed and pre-engraved training data across **non-MuseScore digital engraving engines** — **Verovio** (`domain="printed"`), **LilyPond** (both live `musicxml2ly` renders and native Mutopia `.ly`+PDF pairs, `domain="pre_engraved"`), and companion **OSMD** (`domain="printed"`) — to eliminate `MuseScore 4` / `Leland` template overfitting and close the `OMR-NorthStar v0.3` cross-engraver gap (`delta_engraver`).

## Target Quotas (`VARIANCE.md §2.1`)
- **Live Re-Render Mix (`65%` of `printed`, `60/30/10` internal):** `39%` Verovio / `19.5%` MuseScore 4 / `6.5%` OSMD across all 4 DPI buckets (`115–300 DPI`), portrait & landscape, and `65/35` phone-photo parity.
- **LilyPond Floor (`[P0]` non-zero; `[P1]` `13%` of `pre_engraved`):** Combine native Mutopia (`CC0`/`PD`/`CC-BY`) LilyPond PDF + `.ly` pairs with live `LilyPond 2.24.4` (`musicxml2ly`) renders of commercial-clean PDMX / OpenScore Lieder / Bach Chorale MusicXML scores (incl. `Feta` / `LilyJazz` engraving geometry, beams, slurs, ledger lines, and lyrics).
- **Strict Hygiene (`[P0]`):** Zero MuseScore/Verovio mislabels inside `domain="pre_engraved"`, `0` overlap with `Global EvalBlocklist` (explicitly excluding `aloha-oe` and all `OMR-NorthStar v0.3` works), `100%` `bekern-full` round-trip compile, and strict offline boundary for copyleft engraving binaries (`Verovio` LGPL-3.0, `LilyPond` GPL-3.0).
