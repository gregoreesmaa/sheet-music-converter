# Goal — `praig-smb` (`PRAIG/SMB` — Sheet Music Benchmark)

- **What:** `PRAIG/SMB` (*SMB: A Multi-Texture Sheet Music Recognition Benchmark*, University of Alicante PRAIG, arXiv `2506.10488`), `685` full-page printed Common Western Modern Notation scores rendered on diverse paper textures with per-region bounding boxes and aligned `**kern` / `ekern` encodings.
- **Why We Want It:** High-accuracy full-page classical scores (`Bach`, `Beethoven`, `Chopin`, `Grieg`, `Haydn`, `Hummel`, `Joplin`, `Landini`, `Liszt`, `Mozart`, `Ravel`, `Scarlatti`, `Sousa`, `Weber`) with multi-texture backgrounds and exact `**kern` / region annotations, useful for printed/aged-texture OMR training and layout supervision after NorthStar v0.3 deduplication.
- **Expected Yield & Target Quality Tier:** Up to `685` full-page labelled scores (`GOLD_AUTO_ALIGNED`, subject to strict `0`-overlap filtering against `OMR-NorthStar v0.3`).
- **Legal Basis:** Private TDM training only (zero redistribution) under EU CDSM Art. 4 / Estonian AutÕS § 19² + EU Art. 14 + US 17 U.S.C. § 107 Fair Use + CC 4.0 § 2(a)(2). Live `2026-12-17` check verified `"gated": false` with zero click-wrap. See [`REASONING.md`](REASONING.md).
