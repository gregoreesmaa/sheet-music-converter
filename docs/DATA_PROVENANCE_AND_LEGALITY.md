# Data Provenance, Commercial Legality & EU AI Act Compliance

This document establishes the commercial-clean legal posture, public-domain policy, institutional allowlist/quarantine register, and cryptographic chain-of-custody standard for `sheet-music-converter` and the `UniOMR` neural OMR model family.

---

## 1. Executive Summary — Commercial-Clean Legal Posture

- **100% Permissive Upstream Software & Companion OSS Stack (`MIT OR Apache-2.0`):** Upstream third-party dependencies and companion OSS crates (`mscz-rs`, `doc-photo-degrade`) are dual-licensed under `MIT OR Apache-2.0` with **zero GPL or AGPL runtime dependencies** (transitive crates are strictly `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`, `IJG`). Outbound `sheet-music-converter` source code (`LICENSE` + `NOTICE`), WebUI assets, and UniOMR model weights (`MODEL_LICENSE.txt`) are **Proprietary — All Rights Reserved**.
- **Strict Offline Boundary for Copyleft Data-Prep Tools:** External engraving tools (`Verovio` LGPL-3.0-or-later, `MuseScore 4` GPL-3.0, `LilyPond` GPL-3.0-or-later) are invoked strictly offline as standalone subprocesses/bindings during synthetic training-data rendering and are never linked into, bundled with, or required by any shipping converter, WASM module, WebUI, or ONNX inference runtime. Unused GPL/AGPL Python development packages (`pymupdf`, `Levenshtein`, `python-Levenshtein`, `html2text`) have been removed from the repository `.venv`.
- **3-Tier Training Corpus & Lineage Policy (`VARIANCE.md` §6.1):**
  - **Tier 1 (`TIER1_CLEAN_ROOM`):** Public commercial allowlist (`PDM-1.0`, `CC0-1.0`, `CC-BY-4.0`, `MIT`, `BSD`, `Apache-2.0`, `EU-POPC2-PD-Art14`). Enforced as a hard clean-room gate via `audit_hw_variance.py --strict --tier1-only` (`--disallow-art4`).
  - **Tier 2 (`TIER2_ART4_PRIVATE_TRAIN` — STRICT `EU_LOCAL_ONLY`):** Lawfully accessed, zero-opt-out, zero-click-wrap academic corpora (`musicorpus`, `cvc-muscima` / `muscima++`, `meertens-mtc`) documented in `harvests/<slug>/REASONING.md` (`Decision: PULLED (Private Training Only...`), grounded in **EU CDSM Art. 4 / Estonian AutÕS § 19² + Chapter VIII¹ § 75⁴/§ 75⁶ + CC 4.0 § 2(a)(2)**. Mandatory guardrails: **(1) STRICT `EU_LOCAL_ONLY`** (train solely on Local RTX 4080 SUPER in Estonia — NEVER upload raw archives or shards to US-hosted Hugging Face, Kaggle, Colab, or Modal); **(2) 30-day post-training local purge TTL** (Art. 4(2) / AutÕS § 19²(3)); **(3) Zero redistribution** (never committed to Git, never bundled into `hw-score-sim` sprites, never emitted into public `cc_by_attributions.md`); **(4) Explicit `manifest_lineage_tier` tracking** in `eu_ai_act_art53_summary.json`.
  - **Tier 3 (Permanent HARD-BLOCKED `[P0]` Denylist):** BnF/Gallica/Debussy/CollabScore, Beethoven-Haus/Werkstatt, Morgan Library, DoReMi, MuseScore-Live, `adactio/thesession-data`, `rism-pdm-hw-intl`, `EU_BANNED_POET_IDS`, and `_quarantine`.
  - Model weights (`MODEL_LICENSE.txt`) are governed separately from the repository source-code license (`LICENSE`) and third-party upstream notices (see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)); warm-start and Tier-1 vs. Tier-2 lineage tracking is documented in [`RISKS.md`](../RISKS.md) (`R1`, `R3`).
- **Cryptographic Zero-Contamination Proof (`iter19–iter29+`):** Across `152,796` audited rows (`54,352` unique images) in `iter19–iter23` and up through the **`56,665`-row `iter29`** corpus under [`VARIANCE.md`](../VARIANCE.md) (`v5`), automated SHA-256 and provenance auditing (`tmp-train/mvd/audit_hw_variance.py --strict`) verified **zero quarantined sources**, **zero non-commercial (`CC-BY-NC` / BnF Gallica NC) rows**, **zero banned EU `life+70` copyrighted works**, and **zero evaluation-set leakage** against `suite31_hw`, `OMR-NorthStar v0.2/v0.3`, and `gate20`.

---

## 2. Dual-Jurisdiction Public Domain Policy (US & EU `life+70`)

Every training row relying on Public Domain (`PD` / `PDM 1.0`) rather than an explicit modern open license granted by the rights holder (`CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`) MUST satisfy a conservative dual-jurisdiction floor:

1. **Author & Lyricist Death-Year Safety Floor:** Both `composer_death_year <= 1950` **AND** `lyricist_death_year <= 1950` (providing a 5+ year safety buffer beyond the EU/US `life+70` boundary).
2. **Copyright-Marker Rejection:** Any MusicXML/MEI/manifest rights or creator string containing `©`, `(c)`, `Copyright`, or `All Rights Reserved` is hard-rejected unless accompanied by an explicit `No Copyright`, `Public Domain`, `CC0`, or `PDM` dedication.
3. **Purged EU-Copyrighted OpenScore Lieder Works (Hard-Blocked in CI):** Legal provenance auditing identified three OpenScore Lieder scores whose lyricists died after 1950 (still under EU `life+70` copyright). All three IDs are permanently purged from training manifests and hard-blocked as `[P0]` violations in `tmp-train/mvd/audit_hw_variance.py`:

| Work ID | Lyricist / Poet | Death Year | EU PD Year | Status |
|---|---|---:|---:|---|
| `lc6245973` | Erich Jansen | 1968 | 2039 | **Purged & Hard-Blocked** |
| `lc6198815` | Bruce Blunt | 1957 | 2028 | **Purged & Hard-Blocked** |
| `lc6990723` | Jean Cocteau | 1963 | 2034 | **Purged & Hard-Blocked** |

---

## 3. Institutional IIIF / Open-Access Allowlist & Quarantine Register

### 3.1 Commercial-Clean Institutional Allowlist

| Institution / Platform | RISM Siglum / Identifier | License / Legal Basis | Commercial Training |
|---|---|---|---|
| **SLUB Dresden** | `D-Dl` | PDM 1.0 / CC0-1.0 | Allowed |
| **SBB Berlin** (Staatsbibliothek zu Berlin) | `D-B` | PDM 1.0 / CC0-1.0 | Allowed |
| **BSB Munich** (Bayerische Staatsbibliothek) | `D-Mbs` | PDM 1.0 / CC0-1.0 | Allowed |
| **ÖNB Vienna** (Österreichische Nationalbibliothek) | `A-Wn` | PDM 1.0 / CC0-1.0 | Allowed |
| **Polona / Biblioteka Narodowa** | `PL-Wn` | Domena Publiczna / PDM 1.0 | Allowed |
| **e-manuscripta.ch** (Swiss Archival Consortium) | `CH-*` | PDM 1.0 / CC0-1.0 | Allowed |
| **NIFC** (Narodowy Instytut Fryderyka Chopina) | `PL-Wnifc` | EU CDSM Art. 14 (`EU-POPC2-PD-Art14`) & `CC-BY-4.0` | Allowed (Attribution in `THIRD_PARTY_NOTICES.md`) |
| **Internet Archive** | `archive.org` | Verified PD / PDM 1.0 / CC0 works only | Allowed (per-work PD check) |
| **Wikimedia Commons** | `commons.wikimedia.org` | Verified PD / CC0 / CC-BY works only | Allowed (per-work license check) |
| **RISM** (Répertoire International des Sources Musicales) | `rism.online` | CC0-1.0 / PDM metadata + allowlisted IIIF hosts | Allowed |

### 3.2 Quarantine Register (Hard-Blocked from Commercial Training)

The following sources are **strictly quarantined** and hard-blocked as `[P0]` CI failures in `tmp-train/mvd/audit_hw_variance.py`:

| Source / Pattern | Reason for Quarantine | Permitted Use |
|---|---|---|
| `musicorpus`, `cvc-muscima` / `muscima++`, `meertens-mtc` | Tier-2 Art. 4 / AutÕS § 19² (`CC-BY-NC-SA 4.0`, zero opt-out, zero click-wrap) | **STRICT `EU_LOCAL_ONLY` private training only** (30-day post-train purge TTL; zero US cloud upload; zero redistribution; rejected by `--tier1-only`) |
| `corpus10x-nc` | Unaudited non-commercial bundle | Tier-3 hard-blocked — never train |
| `debussy-omr`, `real-hw-train-debussy`, `hw-debussy-*`, `deb_*`, `gallica`, `bnf.fr`, `btv1b`, `12148_btv1b`, `collabscore` | BnF Gallica non-commercial reuse ToS / paid AI license | Strictly internal evaluation only; zero training |
| `beethoven-haus`, `beethovens-werkstatt`, `morgan-library` | Explicit `robots.txt` / `Content-Signal: ai-train=no` TDM opt-out | Tier-3 hard-blocked — never train |
| `doremi`, `musescore-live`, `adactio/thesession-data` | Unlicensed / explicit AI-training ToS ban | Tier-3 hard-blocked — never train |
| `norbeck`, `nottingham`, `session-org` | Traditional tune archives with mixed/unverified redistribution rights | Excluded from commercial training builds |
| `rism-pdm-hw-intl` | Opening-staff incipits only (not full-page aligned) | Data-hygiene quarantine |
| `hw-sim-train-v03-clean/stage2_strips` | Legacy `80.8%` barline-corrupted synthetic strips | Data-hygiene quarantine |
| `_quarantine` | Explicit quarantine directory/filename marker | Hard-blocked |

### 3.3 Evaluation-Set Isolation Blocklist

Training manifests are checked against the Global EvalBlocklist (`suite31_hw` 45 pieces, `OMR-NorthStar v0.2/v0.3` including v0.3 sibling `065-1-BH-004-violoncello`, `Vault-60`, `gate20`, and `mozart-k458`). Any match triggers an immediate `[P0]` `eval_leakage` failure (`exit 2`).

---

## 4. 14-Field Legal Chain-of-Custody Schema (`mega_corpus_200gb` & Future Harvesters)

All rows ingested into `mega_corpus_200gb` and all new harvesting pipelines MUST record the following 14-field legal chain-of-custody metadata. The mandatory 6-field core gate is enforced in CI via `tmp-train/mvd/audit_hw_variance.py --strict --require-legal-chain`:

| # | Field | Type | Required by `--require-legal-chain` | Description |
|---:|---|---|:---:|---|
| 1 | `license_spdx` | `string` | **Yes (`[P0]`)** | Normalized SPDX / legal basis identifier (e.g. `CC0-1.0`, `PDM-1.0`, `CC-BY-4.0`, `EU-POPC2-PD-Art14`). |
| 2 | `source_url` | `string` | **Yes (`[P0]`)** | Canonical upstream URL or IIIF manifest URI of the fetched asset. |
| 3 | `rights_statement_raw` | `string` | **Yes (`[P0]`)** | Verbatim upstream rights/license string captured at harvest time. |
| 4 | `fetched_at_utc` | `string` | **Yes (`[P0]`)** | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) of acquisition. |
| 5 | `sha256` | `string` | **Yes (`[P0]`)** | Lowercase hex SHA-256 digest of the source file/image for tamper-evident lineage. |
| 6 | `commercial_use_allowed` | `bool` | **Yes (`[P0]`, must be `true`)** | Explicit boolean attestation verified against allowlist & `life+70` rules. |
| 7 | `archive_institution` | `string` | Recommended | Holding institution or corpus publisher (e.g. `SLUB Dresden`, `OpenScore`, `NIFC`). |
| 8 | `work_id` | `string` | Recommended | Canonical work identifier (RISM ID, OpenScore ID, Zenodo record, etc.). |
| 9 | `composer` | `string` | Recommended | Composer full name (normalized). |
| 10 | `composer_death_year` | `int \| null` | Recommended | Verified composer death year (`<= 1950` for PD works). |
| 11 | `lyricist` | `string \| null` | Recommended | Lyricist/poet full name when vocal text is present. |
| 12 | `lyricist_death_year` | `int \| null` | Recommended | Verified lyricist death year (`<= 1950` for PD vocal works). |
| 13 | `attribution_text` | `string \| null` | Required for `CC-BY` | Exact attribution string propagated to `cc_by_attributions.md` and `THIRD_PARTY_NOTICES.md`. |
| 14 | `provenance_tier` | `string` | Recommended | Acquisition tier (`allowlisted_iiif`, `cc0_symbolic`, `cc_by_symbolic`, `synthetic_procedural`). |

---

## 5. EU AI Act Article 53(1)(d) Training-Data Summary Format

To support EU AI Act Article 53(1)(d) general-purpose AI training-data transparency reporting, `tmp-train/mvd/audit_hw_variance.py --emit-legal-ledger <out_dir>` generates two deterministic artifacts from any audited manifest set:

1. **`<out_dir>/eu_ai_act_art53_summary.json`** — structured JSON ledger containing:
   - `schema_version`: `"eu_ai_act_art53_v1"`
   - `generated_at_utc`: ISO-8601 UTC generation timestamp
   - `total_rows` and audited `manifests` list
   - `manifest_lineage_tier`: `"TIER1_CLEAN_ROOM"` or `"TIER2_ART4_PRIVATE_TRAIN"`
   - `art4_private_train_slugs`: per-slug row counts for any Tier-2 Art. 4 sources present
   - `corpus_source_counts`: row counts per upstream archive/corpus
   - `license_breakdown`: row counts and shares per normalized license class + compliance pass/fail counts
   - `era_breakdown`: row counts and shares across `<=18c`, `19c`, `20c_21c` (including v4 sub-buckets `early_20c_1900_1959` & `contemporary_1960_2026`), `unknown`
   - `domain_breakdown`: row counts and shares across `printed`, `pre_engraved`, `hw_sim`, `real_hw_gold`, `real_hw_stitched`, `neg_control`
   - `p0_pass`: boolean gate verdict
2. **`<out_dir>/cc_by_attributions.md`** — human-readable Markdown attribution notice enumerating all detected Tier-1 `CC-BY` corpora/sources in the audited manifests for direct inclusion in release bundles and `THIRD_PARTY_NOTICES.md` (`CC-BY-NC`, `CC-BY-NC-SA`, and `ART4_FAIR_USE_PRIVATE_TRAIN` rows are strictly excluded so private Tier-2 TDM sources never leak into public attribution notices).
