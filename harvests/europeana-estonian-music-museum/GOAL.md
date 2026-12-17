# Goal — `europeana-estonian-music-museum`

## Source Overview
**Estonian Theater and Music Museum** (*Eesti Teatri- ja Muusikamuuseum*, Europeana Dataset `401`), publishing over `6,000` archival music manuscript and sheet-music records via the Estonian Museums Public Portal (`muis.ee`) under an explicit **`CC0-1.0`** Public Domain Dedication.

## Target Gap (`VARIANCE.md v5`)
- Expands **19c and 20c–21c Baltic/Nordic/Estonian** handwritten and archival sheet-music diversity (`estonian_baltic_nordic`) under 100% commercially unrestricted **`CC0-1.0`** (zero attribution requirement, zero copyright ambiguity).
- Feeds **unlabeled RLVR (`--rlvr-grpo`)**, **Kaggle `2×T4` dual-teacher consensus PSEUDO**, and **`PDM/CC0` sprite mining**.

## Target Quality Tier
- Stage 1 (current): `DOWNLOADED_UNLABELED` / `RAW_UNFILTERED` → `UNLABELED_MUSIC_ONLY` after neg-control & staff-density gating.
- Stage 2 (downstream): `PSEUDO_DUAL_TEACHER` via standalone single-page consensus (`pseudo_consensus_filter.py`).
