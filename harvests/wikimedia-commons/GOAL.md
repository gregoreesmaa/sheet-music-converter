# Goal — Wikimedia Commons (`wikimedia-commons`)

## Objective
Harvest commercial-clean (`PDM-1.0`, `CC0-1.0`, `CC-BY-4.0`) historical and modern handwritten music manuscript scans from Wikimedia Commons (`commons.wikimedia.org`) via the MediaWiki API `extmetadata` pipeline (`HWFleet-07`) to expand 19c–21c real-handwriting coverage under `VARIANCE.md v5`, feed unlabeled RLVR / Noisy-Student pseudo-labeling waves, and cross-reference against local digital scores for single-page `real_hw_gold` promotion.

## Target Criteria
- **Commercial Legality:** 100% `PDM-1.0` / `CC0-1.0` / `CC-BY-4.0` with `composer_death_year <= 1950` and `lyricist_death_year <= 1950`; zero `CC-BY-SA`, `CC-BY-NC`, `CC-BY-ND`, `GFDL`, `Fair Use`, `InC`, or BnF Gallica re-uploads.
- **Era Target:** High `20c_21c` and `19c` representation to support `VARIANCE.md v5` real-HW era floors (`19c >= 20%`, `20c_21c >= 35%`, `<=18c <= 45%`).
- **Domain Purity:** Separate genuine handwritten manuscripts from vintage 19c/20c engraved prints before pseudo-labeling or `real_hw_gold` promotion.
- **Eval Isolation:** Zero overlap with `OMR-NorthStar v0.3`, `suite31_hw`, `gate20`, or `hw-mozart-k458`.
