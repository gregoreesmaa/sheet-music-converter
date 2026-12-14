# Goal — OpenScore & Sibling PDM Handwritten Matches (`openscore-hw-matches`)

## Objective
Match high-quality, human-transcribed `CC0-1.0` digital scores (OpenScore Lieder, OpenScore StringQuartets, plus the sibling `bach_chorales_fb` + NIFC Chopin corpora) against `PDM-1.0` historical handwritten manuscript scans from allowlisted IIIF archives (SBB Berlin, SLUB Dresden, BSB Munich, Polona), and promote single-page forced-aligned `(page_image, [m_start, m_end) bekern)` pairs into commercial-clean `real_hw_gold` full-page OMR training data.

## Target Criteria
- **Dual-License Purity:** `PDM-1.0` manuscript images × `CC0-1.0` (OpenScore) / `PDM-1.0` (Bach/Chopin) symbolic ground truth; zero EU-copyrighted OpenScore Lieder lyricists (`lc6245973`, `lc6198815`, `lc6990723` hard-blocked).
- **Eval Isolation:** Strict work-level exclusion of all `suite31_hw`, `gate20`, `OMR-NorthStar v0.3`, and `mscx-5000-test-works` pieces (`0` eval overlap).
- **Single-Page Promotion Rule (`.agents/skills/hw-gold-harvest/SKILL.md`):** Work-level matched pages MUST NOT enter full-page training manifests until single-page canvas/staff-count verification, forced `[m_start, m_end)` + `<sys>` alignment/slicing, and eyeball QA pass.
