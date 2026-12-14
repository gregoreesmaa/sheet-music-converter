# Pointers — OpenScore & Sibling PDM Handwritten Matches (`openscore-hw-matches`)

## On-Disk Data & Manifests (`D:\tmp`)
- **OpenScore Lieder × PDM 1.0 (`53` works / `271` pages):** `D:\tmp\pdm-openscore-hw\` (`manifest.jsonl`, `summary.json`, `USAGE.md`, `pages/`, `bekern/`, `xml/`)
- **OpenScore StringQuartets × PDM 1.0 (`8` works / `96` pages):** `D:\tmp\pdm-openscore-sq-hw\` (`manifest.jsonl`, `summary.json`, `USAGE.md`, `pages/`, `bekern/`, `xml/`)
- **Sibling Bach Chorales + NIFC Chopin × PDM 1.0 (`48` works / `376` pages):** `D:\tmp\pdm-bach-chopin-hw\` (`manifest.jsonl`, `summary.json`, `USAGE.md`, `pages/`, `bekern/`, `xml/`)
- **Unified Real-HW Corpus (`52` works / `288` images):** `D:\tmp\real-hw-corpus\` (`all_labeled_hw.jsonl`, `train_works.jsonl`, `summary.json`, `USAGE.md`)
- **Legacy Mozart SQ Strips (`4` works / `36` images):** `D:\tmp\real-hw-train\` (`split_manifest.json`, `hybrid_staff.jsonl`)
- **Model-Free Alignment Run (`iter16b-v2.4`):** `D:\tmp\real-hw-gold-modelfree-iter16b-v2.4\` (`summary.json`, `manifest.jsonl`)
- **Active Training Manifest (`10` real-HW GOLD rows):** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`6` rows in `D:\tmp\uni_fullpage_iter29.jsonl`)

## Repo Scripts & Documentation
- **Lieder Harvester:** [tmp-train/mvd/harvest_pdm_openscore.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_pdm_openscore.py)
- **StringQuartets Harvester:** [tmp-train/mvd/harvest_openscore_sq_hw.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_openscore_sq_hw.py)
- **Bach + Chopin Harvester:** [tmp-train/mvd/harvest_bach_chopin_hw.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/harvest_bach_chopin_hw.py)
- **Corpus Integrator:** [tmp-train/mvd/incorporate_openscore_hw.py](file:///c:/Users/grego/projects/sheet-music-converter/tmp-train/mvd/incorporate_openscore_hw.py)
- **Mandatory Single-Page Promotion Pipeline:** [.agents/skills/hw-gold-harvest/SKILL.md](file:///c:/Users/grego/projects/sheet-music-converter/.agents/skills/hw-gold-harvest/SKILL.md)
- **Legality & Purged Lyricist Policy:** [DATA_PROVENANCE_AND_LEGALITY.md](file:///c:/Users/grego/projects/sheet-music-converter/docs/DATA_PROVENANCE_AND_LEGALITY.md#L22-L28)
- **Corpus Summary in Progress Log:** [progress.md](file:///c:/Users/grego/projects/sheet-music-converter/progress.md#L2736-L2773)
