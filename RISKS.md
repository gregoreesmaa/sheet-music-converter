# Open Legal, Licensing & Product Risks (`sheet-music-converter`)

**Last Updated:** `2026-12-17` *(aligned with `VARIANCE.md v6` §6.1 3-Tier Policy, `EU_LOCAL_ONLY` + 30-day purge TTL, and `audit_hw_variance.py --tier1-only` lineage governance)*

This document tracks legal, licensing, data-provenance, privacy, and IP risks that have **not yet been fully mitigated**, along with current status and concrete recommended solutions.

*(Engineering & product planning reference — not formal legal counsel.)*

### Already Mitigated (For Reference)
- Root source-code [LICENSE](LICENSE) (`Proprietary — All Rights Reserved`) + [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and separate [MODEL_LICENSE.txt](MODEL_LICENSE.txt) (`Proprietary — All Rights Reserved`, EU-safe liability caveat, zero off-site use or derivative redistribution, TDM/AI-training/distillation opt-out) added (`ab6a850`, `19095c0`, updated to Proprietary — All Rights Reserved).
- `converter/layout-staff/Cargo.toml` license field added (`ab6a850`); trademark-safe MuseScore phrasing & non-affiliation notice added to `mscz-rs/README.md` (`a6619e4`).
- Mislabelled licenses fixed in `pull_corpus100k.py` (`nifc_hw` → `EU-2019/1024-Art14 / POPC-2.3.2-PD`; `debussy-omr` & `openewld` quarantined by default); `"research"` User-Agent replaced with `SheetMusicConverterBot/1.0`; HTTP `TDM-Reservation: 1` checks added to active harvesters; `realism_ref_pool.jsonl` & `uni_fullpage_commercial_clean.jsonl` stripped of BnF Gallica rows (`44e3c2e`).
- Product architecture locked to **100% local/offline on-device execution** (zero datacenter GPU APIs, zero server-side score processing).
- **Commercial-clean training allowlist enforced (`VARIANCE.md v5` §6.1):** `iter19..iter29` and Phase-4 `UniOMR-144M` train strictly on the audited `VARIANCE.md v5` commercial-clean allowlist (`CC0 1.0`, `PDM 1.0`, `CC-BY 4.0`, `MIT`, `Apache-2.0`). `Debussy`/BnF Gallica (`debussy-omr`), `CVC-MUSCIMA` (`CC-BY-NC`), `OpenEWLD` (unless composer & lyricist death `<= 1950`), `DoReMi`, and `rism-pdm-hw-intl` incipits remain strictly quarantined from training (`debussy-omr`'s 8 pages remain internal-eval-only inside `NorthStar` and are excluded from public/commercial redistribution).
- **Explicit Customer OCR Boundary (`2026-12-13`):** External multilingual prose OCR models and font dictionaries are **out of scope** for this repository and handled downstream by the library application. `UniOMR` outputs `ocr_regions[]` normalized bounding boxes, `orientation_deg`, semantic roles, musical anchors, and staff-cleaned crops only (keeping its `+0.25 MB` inline UTF-8 draft solely for standalone `.mscz` testbench exports), avoiding third-party OCR/font licensing bloat in the shipped OMR bundle.

---

## P0 — Must Mitigate Before Commercial Model Release

### R1. Historical Warm-Start Lineage Hygiene & Tier-1 vs. Tier-2 (`ART4`) Separation
- **Status (`2026-12-17`):** **Enforced via 3-Tier `VARIANCE.md` §6.1 Policy + `manifest_lineage_tier` tracking (`TIER1_CLEAN_ROOM` vs. `TIER2_ART4_PRIVATE_TRAIN`) + `audit_hw_variance.py --tier1-only` (`--disallow-art4`) clean-room gate.**
  - Active training runs use either **Tier-1 Clean-Room** (`PDM-1.0`, `CC0-1.0`, `CC-BY-4.0`, `MIT`, `BSD`, `Apache-2.0`) or **Tier-2 Art. 4 Private-Training-Only** (`musicorpus`, `cvc-muscima`/`muscima++`, `meertens-mtc` — strictly **`EU_LOCAL_ONLY`** on Local RTX 4080 SUPER in Estonia, zero US cloud upload, **30-day post-training local purge TTL**, zero redistribution, never bundled into `hw-score-sim` sprites).
  - Historical `iter14–iter16` weights included legacy Debussy/BnF rows (`80` pages) and unfiltered `PDMX`, and `iter19–iter35` warm-started along that chain.
- **Severity / Likelihood:** High / Medium (for strict enterprise/EU commercial IP due diligence or if BGH/CJEU narrows *Kneschke v. LAION* Art. 4 commercial TDM).
- **Potential Solutions:**
  1. **Clean-room `--tier1-only` commercial retrain from scratch (Recommended before commercial GA or upon any adverse BGH/CJEU Art. 4 ruling):** Run a clean-room training run from random initialization strictly gated by `audit_hw_variance.py --strict --tier1-only` (`manifest_lineage_tier == "TIER1_CLEAN_ROOM"`, `art4_private_train_rows == 0`, zero warm-start or KD from pre-`iter19` or Tier-2 weights).
  2. Maintain strict **Estonia `EU_LOCAL_ONLY`** execution + **30-day post-training purge TTL** for all Tier-2 Art. 4 private-training corpora (avoiding US 17 U.S.C. § 106(1) reproduction and complying with EU Art. 4(2) / Estonian AutÕS § 19²(3)).

### R2. Unfiltered `PDMX` UGC & `IMSLP / Internet Archive` Territorial / Edition Rights
- **Status (`2026-12-13`):** Partially mitigated via `VARIANCE.md v5` §6.1 4-line rule (`<= 1950` death gate & `<rights>` sanitizer) in active harvesters; legacy `PDMX` rows require full re-verification before final clean-room release.
- **Risk:**
  - `PDMX` (MuseScore.com user uploads) relies on uploader self-tags (`cc-zero` / `publicdomain`), which routinely mislabel copyrighted modern arrangements or pop/film transcriptions.
  - `IMSLP` / `Internet Archive` pre-1928 US Public Domain ≠ **EU/UK life+70** (composers/lyricists who died after 1955 remain protected in the EU).
  - Modern 20th/21st-century Urtext/critical editions (Henle, Bärenreiter, Peters) carry **25-year published/scientific edition rights** (German UrhG §70, UK CDPA §15) even when the underlying composition is centuries-old PD.
- **Severity / Likelihood:** High / Medium–High.
- **Potential Solutions:**
  1. Enforce a strict metadata filter for `PDMX` and `IMSLP/IA` requiring **composer & lyricist death year `<= 1950`** (clears US PD + EU life+70) **AND edition/engraving year `<= 1995`** (clears 25-year EU/UK typographic/critical edition rights); drop rows lacking verified composer metadata.
  2. For maximum clean-room certainty, restrict the final commercial training manifest to verified `CC0` / `PDM 1.0` / `CC-BY-4.0` corpora (`OpenScore`, `DCML`, `NIFC`, verified IIIF archives, `hw-score-sim`).

### R3. Broken Provenance Chain-of-Title in Anonymized Shards & Pre-Train Gate Hygiene
- **Status (`2026-12-17`):** **Substantially mitigated in `audit_hw_variance.py`:** `--strict` enforces the 3-Tier Policy (Tier-1 Commercial Allowlist, Tier-2 Art. 4 `EU_LOCAL_ONLY` lane requiring both `ART4_PRIVATE_TRAIN_SLUGS` membership AND `Decision: PULLED (Private Training Only` in `harvests/<slug>/REASONING.md` with no license-less bypass, and Tier-3 permanent hard-blocked denylist), `--tier1-only` (`--disallow-art4`) enforces clean-room zero-Art.4 builds, and `--emit-legal-ledger` emits `manifest_lineage_tier` + `art4_private_train_slugs` into `eu_ai_act_art53_summary.json` while preventing `CC-BY-NC` / `CC-BY-NC-SA` / `ART4_FAIR_USE_PRIVATE_TRAIN` leakage into public `cc_by_attributions.md`. Full immutable per-shard-row `provenance_ledger` resolution remains open for clean-room GA.
- **Risk:** Repacking training data into anonymized shards (`pages/shard_XX/...`) can drop upstream URLs, institution sigla, composer death years, edition dates, and license URIs needed for enterprise due diligence or selective 30-day Art. 4(2) purging.
- **Severity / Likelihood:** Medium–High / Medium.
- **Potential Solutions:**
  1. Maintain an immutable sidecar **`provenance_ledger.parquet` / `.jsonl`** mapping every `shard_row_id` → `{source_corpus, lineage_tier, upstream_url_or_ark, institution, composer, composer_death_year, edition_year, license_spdx_or_uri, tdm_optout_checked, sha256, ingested_at, purge_by_utc}`.
  2. Enforce `audit_hw_variance.py --strict --require-legal-chain --emit-legal-ledger <dir>` (plus `--tier1-only` for clean-room GA builds) before every training job, and execute the mandatory **30-day post-training local purge TTL** on all Tier-2 Art. 4 raw archives and extracted caches.

---

## P1 — Must Mitigate Before Public Product Distribution

### R4. Runtime vs. Offline Data-Gen Copyleft Firewall (`pymupdf` AGPLv3, `verovio` LGPLv3)
- **Status (`2026-12-13`):** Shipping browser pipeline uses `pdf.js` (`Apache-2.0`) and `onnxruntime-web` (`MIT`); offline Python `.venv` still contains dev/data-gen packages.
- **Risk:** `pymupdf` (AGPLv3), `verovio` (LGPLv3), `python-Levenshtein` (GPLv2+), and `html2text` (GPLv3+) are offline data-gen/eval tools. They are legally safe while strictly offline, but accidentally reusing `pymupdf` in a shipping app or future web/PDF ingest feature triggers AGPLv3 source-disclosure obligations.
- **Severity / Likelihood:** High (if leaked into runtime) / Medium.
- **Potential Solutions:**
  1. Split Python dependencies into `requirements-runtime.txt` (permissive-only) vs `requirements-datagen.txt` / `requirements-eval.txt`.
  2. For production PDF-to-image ingestion in browser/native apps, use **`pdf.js`** (`Apache-2.0`, vendored in `./vendor/pdfjs` for browser) or **PDFium** (`pdfium-render` in Rust, Apache-2.0 / BSD-3) — never `pymupdf`, Poppler, or Ghostscript.
  3. Add CI license gates: **`cargo-deny`** (`deny.toml` blocking GPL/AGPL/LGPL-only/CC-BY-NC/NONE crates), **`cargo-about`** (auto-generating `THIRD_PARTY_NOTICES.txt` bundled with shipped binaries), and **`pip-licenses`** on any shipping Python environment.

### R5. Complete Machine-Readable TDM Opt-Out (`robots.txt` & `/.well-known/tdmrep.json`)
- **Status (`2026-12-13`):** Active harvesters check HTTP `TDM-Reservation: 1` headers; `robots.txt` + `/.well-known/tdmrep.json` unified caching remains open.
- **Risk:** Missing full `robots.txt` (`TDM` / `AI` / standard directives) and W3C `/.well-known/tdmrep.json` checks leaves a compliance gap under EU DSM Directive Art. 4(3).
- **Severity / Likelihood:** High (EU commercial TDM) / Medium.
- **Potential Solutions:**
  1. Add a shared `tmp-train/mvd/tdm_guard.py` helper cached per host that checks `robots.txt`, `/.well-known/tdmrep.json`, and HTTP `TDM-Reservation: 1`, recording the pass/fail result in each harvested manifest row.

### R6. Non-Encrypted ONNX Model Weight IP Protection
- **Status (`2026-12-13`):** Phase 1–4 ships quantized W4A16 WebGPU (`<= 90 MB` Phase 4 / `117.8 MB` `iter27_s2_6k`) and static INT8 NPU (`.onnx` + `.bin` external weights `<= 155 MB`) artifacts; FP32/BF16 master checkpoints stay private. Weight fingerprinting / embedded packaging remains open for commercial release.
- **Risk:** Raw neural network weights have weak/uncertain copyright protection. Even with `MODEL_LICENSE.txt` (`Proprietary — All Rights Reserved`) in place, shipping loose `.onnx` / `.bin` files makes it easy for competitors to extract and wrap the model in a rival app/SaaS without detection.
- **Severity / Likelihood:** High / Medium–High.
- **Potential Solutions (Without Heavy Crypto DRM):**
  1. **Behavioral / Output Canary Fingerprints:** Bake 2–3 invisible, deterministic canary triggers or beam tie-break signatures into the shipped model so unauthorized commercial cloning can be proven forensically.
  2. **Ship Quantized Inference Weights Only:** Distribute only quantized INT8/INT4 `.onnx` / `.bin` artifacts (harder to fine-tune cleanly); keep FP32/BF16 master checkpoints, teacher models, and training recipes private.
  3. **Lightweight Packaging Speedbump:** Strip ONNX debug/op metadata and optionally embed quantized weights inside compiled native app bundles rather than exposing loose public files.
  4. Require explicit click-wrap acceptance of `MODEL_LICENSE.txt` (`Proprietary — All Rights Reserved`) during app install/first run so contractual restrictions are enforceable.

### R7. Shipping Local App Privacy, Zero-CDN Offline Hygiene & Legal Guardrails
- **Status (`2026-12-13`):** **Phase 1 Task 3 replaces `web/` jsDelivr CDN runtime fetches with same-origin vendored `./vendor/ort` (`MIT`) + `./vendor/pdfjs` (`Apache-2.0`, incl. `cmaps/` + `standard_fonts/`) and adds offline Service Worker `web/sw.js` (precaching app shell + vendored runtimes, bypassing `/models/` to avoid OPFS double-caching, preserving `COOP`/`COEP`/`CORP` headers for `SharedArrayBuffer`).** Dev-only `/__log` telemetry, encrypted-PDF refusal, and marketing/UI copy guardrails remain P1 release checks.
- **Risk:**
  - `web/` (dev capability testbench) includes dev `/__log` endpoint telemetry if exposed outside localhost.
  - Publicly marketing *"scan your commercial Hal Leonard books"* forfeits the *Sony Betamax* local-tool shield (*Grokster* inducement); marketing *"100% accurate"* or *"0 fixes/page"* creates binding statutory conformity warranties under the EU Digital Content Directive (2019/770).
  - Decrypting or bypassing password-protected commercial sheet-music PDFs triggers strict-liability anti-circumvention rules (DMCA §1201 / EU InfoSoc Art. 6).
- **Severity / Likelihood:** High (if violated at launch) / Medium.
- **Potential Solutions:**
  1. Verify zero third-party CDNs remain in `web/` (all `./vendor/ort` and `./vendor/pdfjs` same-origin via `web/sw.js` + `web/serve_lan.py`) and strip/disable dev `/__log` in any public/production build.
  2. In the shipping local app: enforce **zero telemetry and zero external network calls** during score processing, **refuse encrypted/password-protected PDFs** gracefully, and strip EXIF metadata locally during ingest.
  3. **Marketing & UI copy guardrails:** Market exclusively around lawful non-infringing uses (*user-composed handwritten scores, public-domain/IMSLP scores, authorized ensemble/collective library arrangements*); display a concise assistive-tool notice (*"AI-assisted OMR — proofread before performance or publication; you are responsible for rights to process uploaded scores"*); never make `"zero-error"` or `"100% accurate"` consumer claims.

---

## P2 — Future-Proofing & Conditional Triggers

### R8. EU AI Act Classification Memo & Future Scope Triggers
- **Status (`2026-12-13`):** Updated for current `198.8M` (`UniOMR-v2` `pro200m`) and Phase-4 **`144M` (`~141M` deployed Unified Two-Gear `UniOMR`)** scale, including `11`-class `ProseLayoutHead` OCR-region flagging (`ocr_regions[]` bounding boxes, orientation, and musical anchors only — zero bundled external multilingual prose OCR models).
- **Risk:** Narrow music-score OMR + layout/OCR-region detection (`144M` / `~141M` deployed params; vision-to-`bekern` + `ocr_regions[]` boxes only) remains non-high-risk and non-GPAI (EU AI Act Recital 97 / Art. 3(63), well below systemic-risk compute/capability thresholds and strictly single-domain). However, marketing the app for **automated conservatory/exam grading** (Annex III(3)) or expanding into **general multimodal / generative music AI** (Art. 53 GPAI) would trigger formal EU AI Act compliance duties.
- **Severity / Likelihood:** Low–Medium / Low (unless product scope expands).
- **Potential Solutions:**
  1. Maintain a 1-page internal EU AI Act classification memo documenting why `UniOMR` (`144M` deployed / `198.8M` bridge; narrow symbolic OMR + `ocr_regions[]` bounding-box flagging, with external OCR deferred downstream) is non-high-risk and non-GPAI.
  2. Generate an EU AI Act Art. 53(1)(d)-style **Training Data Summary** directly from the provenance ledger (also useful as an investor/enterprise due-diligence packet).
  3. Never market the tool for automated educational grading or assessment.

### R9. SMuFL / Music Font Bundling Compliance (Conditional on Future GUI Preview)
- **Risk:** Currently the converter outputs `.mscz`/MusicXML/`ScoreConversionResponse` JSON (and `web/` uses `Verovio` / `OFL` fonts only when previewing in dev testbench; offline raster training on SIL OFL 1.1 / GPL+FE fonts carries no copyleft taint). If a shipping native app bundles font files (`Leland`, `Bravura`, `Petaluma`, `Emmentaler`, etc.) for embedded score preview, omitting license notices violates SIL OFL 1.1 / GPL+FE.
- **Severity / Likelihood:** Low / Low (conditional).
- **Potential Solutions:**
  1. Only bundle verified SIL OFL 1.1 / MIT / GPL+FE fonts (never legacy proprietary Finale/Sibelius fonts) and include each bundled font's `OFL.txt` / copyright notice in the app distribution.
