# Pointers — Wienbibliothek im Rathaus (`A-Wst`)

## Local Disk (`D:\tmp`)
- **GOLD Wave 2 (Staged, Ready for Alignment):** `D:\tmp\wien_gold_w2\`
  - `oai_musik_cache.jsonl` (`1,525` OAI-PMH `set=Musik` records)
  - `manifest_works.json` (`22` matched works: 13 Schubert, 5 Brahms, 4 Hugo Wolf)
  - `jobs.jsonl` (`269` alignment jobs)
  - `canvases/` (`269` `.jpg` IIIF canvases across `22` work folders), `manifests/` (`22`), `scores/` (`22`)
- **GOLD Wave 1 (Schubert *Winterreise*):** `D:\tmp\imslp_sbb_wien_gold1\`
  - `images/Wienbibliothek_MHc-5391_vlid435712/` (`18` promoted `real_hw_gold` pages in `v5`)
  - `wien_summary.json`, `run_wien_winterreise_gold.py`
- **Mega-Corpus Unlabeled (`fleet_05_wien_us`):**
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\fleet_05_wien_us\` (`497` `.jpg` currently on disk, `0.32 GB`; `ATTRIBUTION_fleet_05_reassigned.md`, `manifest_fleet_05_reassigned.jsonl`)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets.jsonl` (`15,488` Wienbibliothek rows)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\manifest_all_fleets_music_only.jsonl` (`14,314` Wienbibliothek rows)
  - `D:\tmp\mega_corpus_200gb\unlabeled_hw\megacorp_archival_prints_music_only.jsonl` (`309` archival prints)
- **Active Training Manifest:** `D:\tmp\uni_fullpage_v3_140m_v5.jsonl` (`20` Wienbibliothek rows)

## Hugging Face Private Hub (`gregoreesmaa/sheet-music-converter-omr`)
- No dedicated `wien_gold_w2` HF alignment bundle uploaded yet (pending Kaggle/local alignment run on `D:\tmp\wien_gold_w2\jobs.jsonl`).

## Repository Scripts
- `scripts/harvest_wien_gold.py` (OAI-PMH `set=Musik` + IIIF v2 harvester & digital score matcher)
- `scripts/test_harvest_wien_gold.py` (unit tests)
- `scripts/align_cached_hw_symbolic.py` (forced aligner for `jobs.jsonl`)
- `scripts/harvest_imslp_mss_full.py`, `scripts/build_iter28_manifest.py`, `scripts/build_iter29_manifest.py`
- `tmp-train/mvd/prepare_pre_engraved_l8_pool.py` (archival print pool)
