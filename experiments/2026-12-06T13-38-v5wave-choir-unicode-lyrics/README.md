# `2026-12-06T13-38-v5wave-choir-unicode-lyrics` — V5Wave-Choir-Unicode-Lyrics (Multi-Verse Commercial-Clean Choir Unicode Lyrics Wave for `iter27+`)

- **Experiment ID:** `2026-12-06T13-38-v5wave-choir-unicode-lyrics` (`V5Wave-Choir-Unicode-Lyrics`)
- **Status:** `PLANNED (QUEUED)`
- **DAG Dependencies:** `depends_on: []` *(Data-wave build & audit run on CPU; feeds directly into `iter27+` SFT and `text_decoder` training)*
- **Baseline Git SHA:** `5f5ba4d` (`master`)
- **Primary Baselines (Frozen Controls):**
  - **Manifest Baseline (`VARIANCE.md v5`):** `iter25` / `iter26b` training manifest — `choral_melisma_multiverse = 0` pages (v5 `t=3` blind spot), `choral_v3plus < 0.8%` (`[P1]` shortfall).
  - **Model Baseline (Lyric F1):** `iter26b_s2 step_006000_ema.pt` (`NS v0.3 = 55.17`, `24/24 NC PASS`, `lyr F1 = 0.013`).

---

## Summary & Hypothesis

**Single Variable Tested (Multi-Verse Multilingual Choir Lyrics Data Wave):** Close the `VARIANCE.md v5` `choral_melisma_multiverse` (`0 -> >= 150p`) and `choral_v3plus` (`>= 2.0%`) blind spots by curating, filtering, and auditing a strictly **commercial-clean public-domain** vocal/SATB/choral wave (`CPDL-PD`, `OpenScore Lieder`, `PDMX-CC0`, `Polona`, `Mutopia-CC0`) via [`tmp-train/mvd/build_v5wave_choir_unicode.py`](../../tmp-train/mvd/build_v5wave_choir_unicode.py). Every emitted row enforces:

- **Commercial-Clean PD Allowlist (`VARIANCE.md §6.1`):** `CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`; zero `CC-BY-NC`, non-PD, or quarantined sources (`cvc-muscima`, `debussy-omr`/Gallica, `openewld` post-1950, `DoReMi`, `mozart-k458`).
- **Multi-Verse & Melisma Coverage:** Stacked verses `v1..v4+` (`<sys_lyr>` .. `<sys_lyr:4>`), hyphenated syllables, and melisma extenders (`___` / `‿`), verified against `variance_v5_10d.py`.
- **Unicode Diacritics & Multilingual Scripts (`>= 25%` diacritics floor):** Estonian/Finnish (`ä/ö/ü/õ/š/ž/å`), German (`ä/ö/ü/ß`), French (`é/è/ê/ç/œ`), Italian, Latin, Polish (`ą/ć/ę/ł/ń/ó/ś/ź/ż`), Cyrillic, Greek, and CJK — all Unicode NFC-normalized.
- **Strict Layer-3 Non-Poisoning Hygiene:** `layer_mask == 15` enforced on 100% of rows, zero `U+FFFD` / `U+26A0`, zero copyright `<dir>` leaks, zero `<harm>`-in-`<dir>` leaks, and 100% 14-field Canonical Row Schema + `var10` compliance.

**Why We Expect It to Help:** Current `iter26b` checkpoints score `lyr F1 = 0.013` because multi-verse stacked choral lyrics with melismas (`___`/`‿`) and non-ASCII UTF-8 diacritics are severely underrepresented (`choral_melisma_multiverse = 0` pages), starving the byte-level `text_decoder` and `<sys_lyr>` spans. Adding `>= 150` verified `choral_melisma_multiverse` pages (`choral_v3plus >= 2%`, `>= 25%` diacritics) without UTF-8 corruption or copyright `<dir>` poisoning directly trains `text_decoder` + `<sys_lyr>` to lift `lyr F1: 0.013 -> >= 0.25` in `iter27+` while preserving clean printed/HW note F1 and `24/24 NC PASS`.

---

## Quick Links

- **Execution Plan, Commands & Decision Tree:** [`PLAN.md`](PLAN.md)
- **Outcome Report:** `OUTCOME.md` *(to be written immediately upon completion via `.agents/skills/experiment-finished/SKILL.md`)*
- **Builder & Audit Script:** [`tmp-train/mvd/build_v5wave_choir_unicode.py`](../../tmp-train/mvd/build_v5wave_choir_unicode.py)
- **Unit Tests:** [`tmp-train/mvd/test_build_v5wave_choir_unicode.py`](../../tmp-train/mvd/test_build_v5wave_choir_unicode.py) (`56/56` PASS)
- **Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`):**
  - Run ledger: `runs/2026-12-06T13-38-v5wave-choir-unicode-lyrics.json`
  - Sharded wave artifact: `datasets/v5wave_choir_unicode_lyrics.tar`
  - Manifest & audit report: `datasets/v5wave_choir_unicode_lyrics_manifest.jsonl`, `evals/2026-12-06T13-38-v5wave-choir-unicode-lyrics_audit.json`
