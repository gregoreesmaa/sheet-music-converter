# Goal — `open-faust`

## Source Overview
**OPEN Faust** (*Peter Joseph von Lindpaintner's Ouverture, Entreacte, Chöre und Lieder zu Goethes Faust (1832)*), a digital scholarly music edition published by **KreativInstitut.OWL**, **Zentrum Musik – Edition – Medien (ZenMEM, Paderborn University)**, and the **Academy of Sciences and Literature Mainz**, archived on **RADAR4Culture** (`DOI: 10.22000/uupxmgkq94r0jpsk`) and maintained in Edirom Online (`https://git.uni-paderborn.de/kio/open-faust`).

## Target Gap (`VARIANCE.md v5`)
- Provides **19th-century (`1832`) German/Austrian historical manuscript & archival theatrical score facsimiles** (`7` distinct sources: `source_a1`..`source_c`) paired with **exact MEI `<facsimile><zone type="measure">` bounding boxes** (`22,686` measure bboxes across `1,031` music pages) AND scholarly MEI edition encodings (`content/edition/`).
- Directly supports **measure-bbox layout supervision**, **real-HW RLVR (`--rlvr-grpo`)**, **Kaggle `2×T4` dual-teacher consensus PSEUDO**, and future **GOLD single-page alignment** against the `edition/` MEI scores.

## Target Quality Tier
- Stage 1 (current): `UNLABELED_MUSIC_ONLY` (100% verified music notation pages gated by `n_measure_zones >= 1`, with exact measure-level `<zone>` bboxes in `zones_index.jsonl`).
- Stage 2 (downstream): `PSEUDO_DUAL_TEACHER` and potential `GOLD_AUTO_ALIGNED` (using the paired `edition/` MEI files).
