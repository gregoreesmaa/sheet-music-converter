# Legal & TDM Reasoning — `musicorpus` (`MusiCorpus v1.0`)

- **Decision:** `PULLED (Private Training Only — Zero Redistribution; STRICT EU_LOCAL_ONLY)`
- **Review Date:** `2026-12-17` *(Hardened post-10-Agent Legal Red-Team Audit)*
- **Local Staging Path:** `D:\tmp\hw-nc-cleared\musicorpus\musicorpus_v1.0.zip` (`15,096,020,798` bytes / `14.06 GB`) — **Estonia Local Disk ONLY (NEVER upload to US cloud)**

---

## 1. Dataset Profile & Forensic Provenance Audit (`1,309` `metadata.json` Verified)

- **Dataset Name:** `MusiCorpus v1.0` (Charles University, Institute of Formal and Applied Linguistics — ÚFAL / LINDAT/CLARIAH-CZ, in collaboration with CVC / UAB)
- **Canonical Source URL:** `http://hdl.handle.net/20.500.12800/1-6147` → `https://lindat.mff.cuni.cz/repository/items/7483c0a9-4184-4b1e-9834-1b8fb7cdd465`
- **Direct Bitstream URL:** `https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/fdf9ba56-1854-45fc-a8d2-311dfb3ad8c3/content`
- **Exact License String:** `Creative Commons - Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)` (`http://creativecommons.org/licenses/by-nc-sa/4.0/`, LINDAT `dc.rights.label: PUB`)
- **Volume & Format:** `1,309` pages of historical sheet music (handwritten archival manuscripts from European memory institutions; `1,244` verified full-page `bekern` rows converted) paired with MusicXML transcriptions, layout segmentation, metadata, and symbol-level annotations.
- **Forensic Archive & Composer Verification (`1,309/1,309` `metadata.json` Audited):**
  - **7 Verified Public Catalan & Czech Memory Institutions ONLY:** `0` BnF/Gallica, `0` Beethoven-Haus, `0` Morgan Library, and `0` modern commercial publishers.
  - **Composer Death-Year Audit:** `0` confirmed post-1955 composers across all `1,309` pages — all named composers died `<= 1950` (clearing EU `life+70` with a 5+ year buffer).
  - **US PD Publication-Date Note:** `2` pages of *Kaprál* (`1931`) enter US Public Domain on **`2027-01-01`** (already EU PD; trained strictly under `EU_LOCAL_ONLY` territoriality below).

---

## 2. Live Opt-Out & Access Check (`2026-12-17`)

- **Lawful Open Access Confirmed:** **YES.** `dc.rights.label = PUB`; unauthenticated `HTTP HEAD` and `GET` to the LINDAT DSpace 7 bitstream endpoint returned `HTTP 200 OK` (`Content-Length: 15096020798`) with zero login, zero paywall, and zero authentication bypass.
- **Live `robots.txt` Check (`https://lindat.mff.cuni.cz/robots.txt`):** Returns `HTTP 200 OK`. Standard DSpace 7 crawl-hygiene rules only (disallowing `/repository/search`, `/repository/browse`, `/repository/*?f.`, `/repository/admin/*`, `/repository/*allzip$`). **Zero** AI/TDM user-agent blocks (`GPTBot`, `ClaudeBot`, `CCBot`, etc. are absent) and **zero** disallow on `/repository/server/api/core/bitstreams/*`.
- **Machine-Readable TDM Opt-Out Headers:** Verified on `HEAD` to the bitstream endpoint:
  - `tdm-reservation`: `None` (absent)
  - `Content-Signal`: `None` (absent)
  - `X-Robots-Tag`: `None` (absent)
- **Click-Wrap / Signed NC EULA:** **NONE.** No click-through agreement, no signed non-commercial research contract, and no gated request form.

---

## 3. Specific Legal Reasoning — Explicit Layer Bifurcation & Calibrated Caveats

### Layer A — `image.jpg` Archival Manuscript Scans (Public Domain + EU Art. 14)
- All `1,309` underlying manuscripts originate from 7 Catalan & Czech public memory institutions with all named composers dying `<= 1950` (`0` confirmed post-1955 composers; `2p` Kaprál 1931 enters US PD `2027-01-01`).
- Faithful two-dimensional archival digitizations of Public Domain visual works attract **no** new copyright or related rights under **EU CDSM Directive (2019/790) Art. 14**, **CJEU *Painer* (C-145/10)** (absence of free and creative choices), and **US *Bridgeman Art Library v. Corel* (36 F. Supp. 2d 191)**.

### Layer B — CVC/ÚFAL `CC-BY-NC-SA 4.0` MusicXML & Symbol Annotations (EU Art. 4 / AutÕS § 19² + § 75⁴/§ 75⁶)
- **Art. 14 does NOT apply to Layer B:** The newly created CVC/ÚFAL MusicXML transcriptions, layout annotations, and curated database structure carry independent copyright and/or *sui generis* database rights (`CC-BY-NC-SA 4.0`).
- **Statutory TDM Clearance (EU + Estonia):** Cleared strictly via **EU CDSM Directive (2019/790) Art. 4** and its Estonian transposition — **AutÕS § 19²** (copyright TDM exception) together with **Chapter VIII¹ § 75⁴ / § 75⁶** (*sui generis* database extraction exception) — because lawful open access exists (`dc.rights.label: PUB`) and zero machine-readable Art. 4(3) reservation of rights is present.
- **Creative Commons 4.0 § 2(a)(2) & CDSM Art. 7(1) Contractual-Override Distinction:**
  - Unlike CDSM Art. 3 (research TDM), CDSM Art. 7(1) does not render Art. 4 non-overridable by contract; however, here there is **zero click-wrap or signed NC contract**, AND **CC 4.0 Legal Code § 2(a)(2)** expressly provides that the license does *not* reduce, limit, or restrict any statutory exception or limitation (including EU Art. 4 / AutÕS § 19² TDM).
  - A `CC-BY-NC-SA 4.0` tag is a human-readable redistribution license grant, **not** a machine-readable Art. 4(3) TDM opt-out. Because training proceeds under statutory TDM without redistributing the dataset, neither `-NC` nor `-SA` (ShareAlike) attaches to the trained UniOMR statistical weights.

### Calibrated Legal Caveats & Contingencies
1. **Estonian AutÕS § 19² `"sealhulgas"` Phrasing vs. CDSM Recital 18:** Estonian AutÕS § 19² uses inclusive phrasing (`"sealhulgas"`) when referencing automated analysis of text and data; consistent with EU CDSM Recital 18 (Directive-conformant interpretation), statutory TDM covers automated pattern/correlation extraction for statistical ML training where no Art. 4(3) opt-out applies.
2. ***Kneschke v. LAION* (OLG Hamburg `5 U 104/24`, Dec 10, 2025):** While *Kneschke* supports statutory TDM for dataset ingestion/training, its primary ratio rested on **Art. 3** (non-commercial scientific research) and **BGH *Revision* was granted**. **Contingency Trigger:** If the BGH or CJEU subsequently narrows Art. 4(1) commercial TDM in a way that excludes commercial model training on `CC-BY-NC-SA` annotations, `musicorpus` will be immediately dropped and retrained out in the next clean-room `--tier1-only` run.
3. ***GEMA v. OpenAI* (LG München I `42 O 14139/24`, Nov 11, 2025) Anti-Memorization Defense:** *GEMA* targeted verbatim memorization and generative regurgitation of protected song lyrics inside LLM weights. UniOMR is strictly **discriminative** (image-to-notation transcription of user-supplied pages, non-generative), **lyrics-free (`Always-OCR` — zero lyric text ingested or emitted)**, and trained with **capped epochs** (`--max-run-epochs-per-bucket`), eliminating verbatim memorization/regurgitation risk.
4. **US *Thomson Reuters v. Ross Intelligence* (3d Cir. Sept 29, 2026; *en banc* denied Dec 2, 2026) Factor 4 Nuance:** The Third Circuit's affirmance underscores heightened Factor 4 (market substitution / derivative training-data licensing market) scrutiny under US 17 U.S.C. § 107 where non-generative training substitutes for a licensed data product. While UniOMR does not compete with an academic archival MusicXML corpus, we **do NOT rely on US § 107 for ingestion/training** — instead we enforce **strict `EU_LOCAL_ONLY` territoriality** below so that zero reproduction occurs in the United States under 17 U.S.C. § 106(1).
5. **EU AI Act Art. 3(63) Narrow-Model Distinction:** UniOMR (`144M` parameters) is a narrow, single-purpose OMR vision-to-notation model, outside the scope of General-Purpose AI (GPAI) models under EU AI Act Art. 3(63).

---

## 4. Mandatory Operational Safeguards

- **STRICT `EU_LOCAL_ONLY` TERRITORIAL RULE:** Train **solely on Local RTX 4080 SUPER in Estonia**. **NEVER** upload raw `musicorpus` archives, extracted pages, or training shards containing `musicorpus` rows to US-hosted Hugging Face, Kaggle, Google Colab, or Modal (preserves Estonia/EU territoriality under AutÕS § 19² and avoids any US 17 U.S.C. § 106(1) reproduction).
- **Mandatory 30-Day Post-Training Local Purge TTL (EU Art. 4(2) / AutÕS § 19²(3)):** Raw archives (`D:\tmp\hw-nc-cleared\musicorpus\`) and extracted page caches (`D:\tmp\hw-nc-cleared\extracted_pages\musicorpus*\`) are retained strictly for the active TDM training window and **MUST be purged from local disk within 30 days after training completion** (retaining only provenance hashes/audit logs).
- **Zero Redistribution:** Raw images, MusicXML transcriptions, and symbol annotations from `MusiCorpus v1.0` are **NEVER** redistributed, committed to Git, bundled into WebUI/WASM/ONNX artifacts, or served to end users.
- **Lineage Tracking & `--tier1-only` Clean-Room Escape Hatch:** Tagged `art4_slug="musicorpus"`, `license="CC-BY-NC-SA-4.0"`, and recorded under `manifest_lineage_tier="TIER2_ART4_PRIVATE_TRAIN"` in `eu_ai_act_art53_summary.json` (never emitted into public `cc_by_attributions.md`).
- **OMR-NorthStar v0.3 Eval-Leakage Check:** Verified `0` overlap (exact hash + archive/work ID) against `OMR-NorthStar v0.3` (`261` pages) and `Vault-60`.
