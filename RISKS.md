# Open Legal, Licensing & Product Risks (`sheet-music-converter`)

This document tracks legal, licensing, data-provenance, and IP risks that have **not yet been mitigated**, along with concrete recommended solutions.

*(Engineering & product planning reference — not formal legal counsel.)*

### Already Mitigated (For Reference)
- Root source-code [LICENSE](LICENSE) (MIT), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and separate proprietary local-only [MODEL_LICENSE.md](MODEL_LICENSE.md) (no accuracy guarantees, EU-safe liability cap, no redistribution/distillation) added (`ab6a850`, `19095c0`).
- `converter/layout-staff/Cargo.toml` license field added (`ab6a850`); trademark-safe MuseScore phrasing & non-affiliation notice added to `mscz-rs/README.md` (`a6619e4`).
- Mislabelled licenses fixed in `pull_corpus100k.py` (`nifc_hw` → `EU-2019/1024-Art14 / POPC-2.3.2-PD`; `debussy-omr` & `openewld` quarantined by default); `"research"` User-Agent replaced with `SheetMusicConverterBot/1.0`; HTTP `TDM-Reservation: 1` checks added to active harvesters; `realism_ref_pool.jsonl` & `uni_fullpage_commercial_clean.jsonl` stripped of BnF Gallica rows (`44e3c2e`).
- Product architecture locked to **100% local/offline execution on the user's computer** (no server-side score processing; `web/` is strictly a local dev PoC).

---

## P0 — Must Mitigate Before Commercial Model Release

### R1. Warm-Start & KD Lineage Contamination in Iter 14 / 15 / 16 Checkpoints
- **Risk:** Although `debussy-omr` (BnF Gallica non-commercial ToS) is now quarantined in new scripts, `80` legacy Debussy pages sit inside the anonymized `iter14_base` shards, and unfiltered `PDMX` rows were used in Iter 14 (`v2a` teacher), Iter 15, and Iter 16 warm-start runs. Shipping weights warm-started or distilled from those checkpoints carries legacy provenance risk for EU/French commercial deployment or enterprise due diligence.
- **Severity / Likelihood:** High / Medium–High.
- **Potential Solutions:**
  1. **Clean-room commercial retrain from scratch (Recommended):** Once architecture and training recipes converge, run a single final commercial training run **from random initialization** (including Stage-0 SSL if used, with zero warm-start or KD from Iter 14/15/16) strictly on the audited Commercial-Clean Manifest.
  2. Alternatively, obtain a written commercial reuse license from BnF (*Gallica*) for the 33 Debussy manuscripts if ever retaining them.

### R2. Unfiltered `PDMX` UGC & `IMSLP / Internet Archive` Territorial / Edition Rights
- **Risk:**
  - `PDMX` (MuseScore.com user uploads) relies on uploader self-tags (`cc-zero` / `publicdomain`), which routinely mislabel copyrighted modern arrangements or pop/film transcriptions.
  - `IMSLP` / `Internet Archive` pre-1928 US Public Domain ≠ **EU/UK life+70** (composers/lyricists who died after 1955 remain protected in the EU).
  - Modern 20th/21st-century Urtext/critical editions (Henle, Bärenreiter, Peters) carry **25-year published/scientific edition rights** (German UrhG §70, UK CDPA §15) even when the underlying composition is centuries-old PD.
- **Severity / Likelihood:** High / Medium–High.
- **Potential Solutions:**
  1. Add a strict metadata filter for `PDMX` and `IMSLP/IA` requiring **composer & lyricist death year `<= 1950`** (clears US PD + EU life+70) **AND edition/engraving year `<= 1995`** (clears 25-year EU/UK typographic/critical edition rights); drop rows lacking verified composer metadata.
  2. For maximum clean-room certainty, restrict the final commercial training manifest to verified `CC0` / `PDM 1.0` / `CC-BY-4.0` corpora (`OpenScore`, `DCML`, `NIFC`, verified IIIF archives, `hw-score-sim`).

### R3. Broken Provenance Chain-of-Title in Anonymized Shards & Missing Pre-Train Gate
- **Risk:** Repacking training data into anonymized shards (`pages/shard_XX/...`) drops upstream URLs, institution sigla, composer death years, edition dates, and license URIs. Investors, enterprise buyers, or auditors asking *"prove the license of every image in this checkpoint"* cannot currently be answered from the shard alone, nor can selective purging be run cleanly.
- **Severity / Likelihood:** Medium–High / High.
- **Potential Solutions:**
  1. Maintain an immutable sidecar **`provenance_ledger.parquet` / `.jsonl`** mapping every `shard_row_id` → `{source_corpus, upstream_url_or_ark, institution, composer, composer_death_year, edition_year, license_spdx_or_uri, tdm_optout_checked, sha256, ingested_at}`.
  2. Add an automated pre-training **License & Quarantine Gate** asserting `0` NC/ND/SA/InC rows, `0` `gallica.bnf.fr` / `btv1b` ARKs, `0` `cvc-muscima` hashes, and `100%` ledger resolution before any commercial training job starts.

---

## P1 — Must Mitigate Before Public Product Distribution

### R4. Runtime vs. Offline Data-Gen Copyleft Firewall (`pymupdf` AGPLv3, `verovio` LGPLv3)
- **Risk:** `pymupdf` (AGPLv3), `verovio` (LGPLv3), `python-Levenshtein` (GPLv2+), and `html2text` (GPLv3+) are installed in `.venv` for offline data-gen/eval. They are legally safe while strictly offline, but accidentally reusing `pymupdf` in a shipping app or future web/PDF ingest feature triggers AGPLv3 source-disclosure obligations (Artifex enforces aggressively).
- **Severity / Likelihood:** High (if leaked into runtime) / Medium.
- **Potential Solutions:**
  1. Split Python dependencies into `requirements-runtime.txt` (permissive-only) vs `requirements-datagen.txt` / `requirements-eval.txt`.
  2. For production PDF-to-image ingestion in the local app, use **PDFium** (`pdfium-render` in Rust, Apache-2.0 / BSD-3) or **pdf.js** (Apache-2.0) — never `pymupdf`, Poppler, or Ghostscript.
  3. Add CI license gates: **`cargo-deny`** (`deny.toml` blocking GPL/AGPL/LGPL-only/CC-BY-NC/NONE crates), **`cargo-about`** (auto-generating `THIRD_PARTY_NOTICES.txt` bundled with shipped binaries), and **`pip-licenses`** on any shipping Python environment.

### R5. Complete Machine-Readable TDM Opt-Out (`robots.txt` & `/.well-known/tdmrep.json`)
- **Risk:** Active harvesters check HTTP `TDM-Reservation: 1` headers, but do not yet parse `robots.txt` (`TDM` / `AI` / standard directives) or W3C `/.well-known/tdmrep.json` files required for full EU DSM Directive Art. 4(3) compliance.
- **Severity / Likelihood:** High (EU commercial TDM) / Medium.
- **Potential Solutions:**
  1. Add a shared `tmp-train/mvd/tdm_guard.py` helper cached per host that checks `robots.txt`, `/.well-known/tdmrep.json`, and HTTP `TDM-Reservation: 1`, recording the pass/fail result in each harvested manifest row.

### R6. Non-Encrypted ONNX Model Weight IP Protection
- **Risk:** Raw neural network weights have weak/uncertain copyright protection. Even with `MODEL_LICENSE.md` in place, shipping a loose `.onnx` file makes it easy for competitors to extract and wrap the model in a rival app/SaaS without detection.
- **Severity / Likelihood:** High / Medium–High.
- **Potential Solutions (Without Heavy Crypto DRM):**
  1. **Behavioral / Output Canary Fingerprints:** Bake 2–3 invisible, deterministic canary triggers or beam tie-break signatures into the shipped model so unauthorized commercial cloning can be proven forensically.
  2. **Ship Quantized Inference Weights Only:** Distribute only quantized INT8/INT4 `.onnx` artifacts (harder to fine-tune cleanly); keep FP32/BF16 master checkpoints, teacher models, and future commercial recipes private.
  3. **Lightweight Packaging Speedbump:** Strip ONNX debug/op metadata and optionally embed the quantized `.onnx` inside the compiled Rust binary (`include_bytes!`) or app bundle resource rather than exposing a loose public file.
  4. Require explicit click-wrap acceptance of `MODEL_LICENSE.md` during app install/first run so contractual restrictions are enforceable.

### R7. Shipping Local App Legal Guardrails & Dev-Only `web/` Hygiene
- **Risk:**
  - `web/` (dev PoC only) currently posts IP/User-Agent telemetry to `/__log` and loads `pdfjs-dist` + `onnxruntime-web` from `cdn.jsdelivr.net` (GDPR IP leakage if ever exposed publicly).
  - Publicly marketing *"scan your commercial Hal Leonard books"* forfeits the *Sony Betamax* local-tool shield (*Grokster* inducement); marketing *"100% accurate"* or *"0 fixes/page"* creates binding statutory conformity warranties under the EU Digital Content Directive (2019/770).
  - Decrypting or bypassing password-protected commercial sheet-music PDFs triggers strict-liability anti-circumvention rules (DMCA §1201 / EU InfoSoc Art. 6).
- **Severity / Likelihood:** High (if violated at launch) / Medium.
- **Potential Solutions:**
  1. Keep `web/` strictly local/dev-only — never deploy it publicly without removing `/__log` and self-hosting all JS/WASM assets.
  2. In the shipping local app: enforce **zero telemetry and zero third-party CDNs**, **refuse encrypted/password-protected PDFs** gracefully, and strip EXIF metadata locally during ingest.
  3. **Marketing & UI copy guardrails:** Market exclusively around lawful non-infringing uses (*user-composed handwritten scores, public-domain/IMSLP scores, authorized arrangements*); display a concise assistive-tool notice (*"AI-assisted OMR — proofread before performance or publication; you are responsible for rights to process uploaded scores"*); never make `"zero-error"` or `"100% accurate"` consumer claims.

---

## P2 — Future-Proofing & Conditional Triggers

### R8. EU AI Act Classification Memo & Future Scope Triggers
- **Risk:** Narrow OMR (`43.5M` params, vision-to-`bekern` only) is currently non-high-risk and non-GPAI (EU AI Act Recital 97 / Art. 3(63)). However, marketing the app for **automated conservatory/exam grading** (Annex III(3)) or expanding into **general multimodal / generative music AI** (Art. 53 GPAI) would trigger formal EU AI Act compliance duties.
- **Severity / Likelihood:** Low–Medium / Low (unless product scope expands).
- **Potential Solutions:**
  1. Maintain a 1-page internal EU AI Act classification memo documenting why `UniOMR` is narrow/non-high-risk/non-GPAI.
  2. Generate an EU AI Act Art. 53(1)(d)-style **Training Data Summary** directly from the provenance ledger (also useful as an investor/enterprise due-diligence packet).
  3. Never market the tool for automated educational grading or assessment.

### R9. SMuFL / Music Font Bundling Compliance (Conditional on Future GUI Preview)
- **Risk:** Currently the converter outputs `.mscz`/MusicXML only and bundles zero fonts (offline raster training on SIL OFL 1.1 / GPL+FE fonts carries no copyleft taint). If a future GUI adds built-in score rendering and bundles font files (`Leland`, `Bravura`, `Petaluma`, `Emmentaler`, etc.), omitting license notices violates SIL OFL 1.1 / GPL+FE.
- **Severity / Likelihood:** Low / Low (conditional).
- **Potential Solutions:**
  1. Only bundle verified SIL OFL 1.1 / MIT / GPL+FE fonts (never legacy proprietary Finale/Sibelius fonts) and include each bundled font's `OFL.txt` / copyright notice in the app distribution.
