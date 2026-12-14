# Progress — `bnf-gallica`

- **2026-11-26 – 2026-11-28 (Initial Stage & Pre-`iter19` Usage):**
  - Staged `HugoSchtr/debussy-omr-fullpage-lvl` (`33` train works, `94` full pages: `89` portrait, `5` landscape) to `D:\tmp\debussy-omr\train_pages\` and `HugoSchtr/debussy-omr-system-lvl` (`33` train works, `455` systems → `440` converted + `1` rescued piano, `15` skipped, `173` `hybrid_staff_rows`) to `D:\tmp\real-hw-train-debussy\`.
  - `4` held-out portrait multi-system works (`hw-debussy-vetement-du-blesse`, `hw-debussy-berceuse-heroique`, `hw-debussy-la-plus-que-lente`, `hw-debussy-lindaraja`; `8` pages) were isolated with strict `0`-overlap work-level split for internal evaluation.
  - `80` legacy Debussy pages were included in historical `iter14_base` shards (`iter14–iter16`).
- **2026-11-29 – 2026-12-02 (`LegalAudit-08` Quarantine & Replacement):**
  - Legal provenance review identified that despite the Hugging Face dataset card's `CC-BY-4.0` / `NOASSERTION` metadata, the underlying manuscript scans originate from **BnF Gallica** (`gallica.bnf.fr`, ARK `12148/btv1b*`), whose Terms of Service restrict reuse to non-commercial use without a separate paid BnF license.
  - Added `.QUARANTINED_NO_TRAIN.json` markers to both `D:\tmp\debussy-omr\` and `D:\tmp\real-hw-train-debussy\`.
  - Commit `44e3c2e`: stripped BnF Gallica rows from `realism_ref_pool.jsonl` and `uni_fullpage_commercial_clean.jsonl`, quarantined `debussy-omr` by default in `pull_corpus100k.py`, and added `5` commercial-safe `PDM 1.0 × CC0` portrait holdout works (`40 → 45` in `suite31_hw`) as zero-Gallica replacements.
- **2026-12-03 – 2026-12-14 (Enforced CI Hard-Block):**
  - Hard-blocked all patterns (`debussy-omr`, `real-hw-train-debussy`, `hw-debussy-*`, `deb_*`, `gallica`, `bnf.fr`, `btv1b`, `12148_btv1b`) as `[P0]` failures in `audit_hw_variance.py --strict`, `build_commercial_clean_manifest.py`, and all active harvesters.
  - Verified **`0` BnF Gallica rows** across `152,796` audited rows in `iter19–iter23` and all `56,665` rows of `iter29`.
  - Pre-`iter19` warm-start lineage (`80` historical `iter14_base` pages) remains tracked in `RISKS.md` (`R1`) for clean-room from-scratch retrain prior to commercial GA.
