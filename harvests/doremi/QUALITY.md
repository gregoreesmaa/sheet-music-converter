# Quality — `doremi`

- **Quality Enum:** `SYNTHETIC_EXACT` *(upstream `DoReMi` consists of clean Dorico-engraved synthetic scores with exact MusicXML/MEI/OMR symbolic ground truth, but `0` files were ever downloaded locally due to missing dataset license)*

## Quality Notes
- **Upstream Characteristics:** Native Dorico (`Bravura` SMuFL) engraving with exact symbolic ground truth — high engraving fidelity, which is why it was evaluated for the `10%` Dorico/Sibelius/Finale/Capella pre-engraved bucket in `VARIANCE.md v5`.
- **Training Eligibility:** **Ineligible (`0` rows)** — blocked strictly on missing explicit dataset `LICENSE` / unclear redistribution rights.
- **Commercial-Clean Replacement:** Native `Bravura` renders via MuseScore/Verovio plus PDF `/Creator`/`/Producer`-verified `PD`/`CC0`/`CC-BY` Dorico/Sibelius/Finale/Capella archival prints (`prepare_pre_engraved_l8_pool.py`).
