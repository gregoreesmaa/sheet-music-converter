# Quality — `rlvr-megacorp-10k`

- **Quality Enum:** `UNLABELED_MUSIC_ONLY`

## Screening, Purity & Empirical Downstream Signal
- **Two-Stage Screening Pipeline:**
  1. **Music-Only Visual Prune (`prune_megacorp_music_only.py`):** Removed covers, title pages, blank pages, blank staves, unsplit double spreads, and unreadable scans from the `250,314`-page Mega-Corpus (`210,222` kept, `83.98%`).
  2. **Strict Pure-HW Filter (`repack_rlvr_10k.py` → `is_pure_hw_strict()`):** Hard-excluded `PRINT_EXCLUDE_SUBS` (Wikimedia, Internet Archive/IMSLP prints, Erstdruck/Erstausgabe/Klavierauszug, Peters/Breitkopf/Schott/Ricordi/Durand/Schirmer/Novello/Henle/etc.) and required explicit manuscript cues (`autograph`, `manuscript`, `handschrift`, `mus.ms`, `rękopis`, `ms.`/`hs.`) on mixed archives (`polona`, `nifc`, `kramerius`, `e-manuscripta`, `alvin`).
- **Visual Eyeball QA:** `12`-tile random blind eyeball sheet rendered at pack time (`D:\tmp\mega_corpus_200gb\rlvr_megacorp_10k_eyeball.jpg`) verifying genuine handwritten scores, single-page framing, and zero non-music/print contamination.
- **Structural Density:** **`88.61%`** (`8,861 / 10,000`) are `3+`-staff systems, directly targeting multi-staff orchestral/choral/chamber HW density where SFT models struggle.
- **Empirical RLVR Validation:**
  - `EXP-L6-Unified` (on `iter25_s2 4k` EMA): **`PROMOTE`** (`NS v0.3 = 55.75`, `24/24` NC PASS).
  - `EXP-L6b` (on `iter26b_s2 4k` EMA): **`PROMOTE`** (`NS v0.3 = 57.75` [`+3.58` over `54.17` base], `HWM = 44.23` [`+1.07`], `HWM CFR` dropped `30.0% -> 20.0%`, `med_wFPP = 15.0` all-time low, `24/24` NC PASS).
  - `EXP-L6c` (on cooled `iter27_s2 6k` EMA): `DISCARD` (`-1.77` NS) — confirmed regime boundary (RLVR helps pre-cooldown SFT checkpoints, not post-WSD cooled ones).
