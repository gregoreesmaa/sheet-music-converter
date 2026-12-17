# Legal & TDM Reasoning — `cvc-muscima` (`CVC-MUSCIMA` + `MUSCIMA++ v2.0`)

- **Decision:** `PULLED (Private Training Only — Zero Redistribution; STRICT EU_LOCAL_ONLY)`
- **Review Date:** `2026-12-17` *(Hardened post-10-Agent Legal Red-Team Audit)*
- **Local Staging Paths (Estonia Local Disk ONLY — NEVER upload to US cloud):**
  - `D:\tmp\hw-nc-cleared\cvc-muscima\CVCMUSCIMA_WI.zip` (`984,118,102` bytes / `938.5 MB`, `1,000` 21c modern HW pages across 50 writers × 20 pages)
  - `D:\tmp\hw-nc-cleared\muscima-pp\MUSCIMA-pp_v2.0.zip` (`11,080,517` bytes / `10.57 MB`, `140` MuNG symbol-graph annotated pages / `~91k` MuNG primitives)

---

## 1. Dataset Profile & Honest Underlying-Repertoire Disclosure

- **Dataset Names:**
  - `CVC-MUSCIMA` (Writer Identification / full-page corpus, Computer Vision Center — UAB, Fornés et al. 2012)
  - `MUSCIMA++ v2.0` (ÚFAL, Charles University / OMR-Research, Hajič jr. & Pecina 2017 / v2.0 release)
- **Canonical Source URLs:**
  - `CVC-MUSCIMA` Live Canonical UAB Page: `http://pages.cvc.uab.es/cvcmuscima/index_database.html`
  - `CVC-MUSCIMA WI` Download Mirror: `https://github.com/apacha/OMR-Datasets/releases/download/datasets/CVCMUSCIMA_WI.zip` (official mirror maintained by OMR-Research / `omrdatasettools`; legacy `http://www.cvc.uab.es/cvcmuscima/CVCMUSCIMA_WI.zip` returned `HTTP 404`)
  - `MUSCIMA++ v2.0`: `https://github.com/OMR-Research/muscima-pp/releases/download/v2.0/MUSCIMA-pp_v2.0.zip` (official GitHub release `v2.0`)
- **Exact License Strings:**
  - `CVC-MUSCIMA`: **`CC-BY-NC-SA 4.0`** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International — corrected from earlier shorthand `CC-BY-NC` per live canonical UAB database page)
  - `MUSCIMA++ v2.0`: **`CC-BY-NC-SA 4.0`** (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International)
- **Volume & Format:** `1,000` modern 21c handwritten pages (`50` adult musicians × `20` standardized pages) + `140` pages with dense MuNG (Music Notation Graph) XML symbol-level & structural annotations (`~91k` symbols).
- **Era & Underlying Work Status (Prior Blanket PD Claim Retracted):**
  - The `1,000` handwritten sheets (`2011–2012`) and `~91k` MuNG symbol graphs are **newly created contemporary works** (protected by UAB CVC / Charles University copyright and *sui generis* database rights).
  - Furthermore, the prior blanket claim that all 20 underlying excerpts are Public Domain is **retracted**: the 20 uncataloged repertoire excerpts include **20th-century French excerpts (`p001`, `p004`)** whose underlying composer copyright status is not verified dual-jurisdiction PD.
  - Accordingly, **this dataset does NOT rely on Public Domain status or EU Art. 14** — it relies **purely** on statutory TDM clearance (**EU CDSM Art. 4 / Estonian AutÕS § 19² + Chapter VIII¹ § 75⁴/§ 75⁶ + CC 4.0 § 2(a)(2)**) under strict `EU_LOCAL_ONLY` territoriality.

---

## 2. Live Opt-Out & Access Check (`2026-12-17`)

- **Lawful Open Access Confirmed:** **YES.** Both `CVCMUSCIMA_WI.zip` (`HTTP 200 OK`, `Content-Length: 984118102`) and `MUSCIMA-pp_v2.0.zip` (`HTTP 200 OK`, `Content-Length: 11080517`) are publicly accessible via unauthenticated direct `HTTP GET` from official OMR-Research / `apacha` GitHub Releases, and the canonical UAB page (`http://pages.cvc.uab.es/cvcmuscima/index_database.html`) is openly accessible.
- **Live `robots.txt` Check:**
  - `http://www.cvc.uab.es/robots.txt` (`HTTP 200 OK`): Disallows only `/wp-admin/`. Zero TDM/AI opt-out.
  - `https://github.com/robots.txt` (`HTTP 200 OK`): Does **not** disallow `/OMR-Research/`, `/apacha/`, or release downloads (`objects.githubusercontent.com`), and carries no TDM reservation on these repositories.
- **Machine-Readable TDM Opt-Out Headers:** Verified on `HEAD` to both release asset URLs:
  - `tdm-reservation`: `None` (absent)
  - `Content-Signal`: `None` (absent)
- **Click-Wrap / Signed NC EULA:** **NONE.** Direct public download with zero login, zero click-through form, and zero signed NC contract.

---

## 3. Specific Legal Reasoning — Pure EU Art. 4 / AutÕS § 19² Statutory TDM & Calibrated Caveats

1. **EU CDSM Directive (2019/790) Art. 4 / Estonian AutÕS § 19² + Chapter VIII¹ § 75⁴/§ 75⁶:**
   - Because both the 2012 handwritten sheets (`1,000` pages), the `~91k` MuNG graphs, and potentially certain 20c underlying excerpts (`p001`, `p004`) are copyright-protected works and/or *sui generis* databases, ingestion relies **exclusively** on **EU CDSM Art. 4** and Estonian **AutÕS § 19²** (copyright TDM) + **Chapter VIII¹ § 75⁴ / § 75⁶** (*sui generis* database extraction).
   - Both corpora are lawfully and publicly accessible online with **zero** machine-readable Art. 4(3) reservation of rights.
2. **Creative Commons 4.0 § 2(a)(2) & CDSM Art. 7(1) Contractual-Override Distinction:**
   - Although CDSM Art. 7(1) does not prohibit contractual override of Art. 4, there is **zero click-wrap or signed NC contract** here, AND **CC-BY-NC-SA 4.0 § 2(a)(2)** expressly preserves all statutory exceptions and limitations (including EU Art. 4 / AutÕS § 19² TDM).
   - `CC-BY-NC-SA 4.0` is a human-readable redistribution license grant, **not** a machine-readable Art. 4(3) opt-out. Training proceeds solely under statutory TDM without redistributing any dataset files, so neither `-NC` nor `-SA` attaches to the trained UniOMR weights.
3. **Calibrated Legal Caveats & Contingencies:**
   - **Estonian AutÕS § 19² `"sealhulgas"` Phrasing vs. Recital 18:** Interpreted consistently with EU CDSM Recital 18 to cover automated pattern extraction for ML training absent an Art. 4(3) opt-out.
   - ***Kneschke v. LAION* (OLG Hamburg `5 U 104/24`, Dec 10, 2025):** Primary ratio rested on Art. 3 (non-commercial research), and BGH *Revision* was granted. **Contingency Trigger:** If BGH or CJEU narrows Art. 4(1) commercial TDM to exclude commercial training on `CC-BY-NC-SA` datasets, `cvc-muscima` / `muscima++` will be immediately dropped and retrained out in a `--tier1-only` clean-room run.
   - ***GEMA v. OpenAI* (LG München I `42 O 14139/24`, Nov 11, 2025) Anti-Memorization Defense:** UniOMR is strictly **discriminative** (non-generative transcription of user-supplied images), **lyrics-free (`Always-OCR`)**, and trained with **capped epochs**, preventing verbatim memorization or regurgitation.
   - **US *Thomson Reuters v. Ross Intelligence* (3d Cir. Sept 29, 2026; *en banc* denied Dec 2, 2026) Factor 4 Nuance:** Heightened US Factor 4 scrutiny makes relying on US § 107 unnecessary and imprudent; we instead enforce **strict `EU_LOCAL_ONLY` territoriality** so zero reproduction occurs in the US under 17 U.S.C. § 106(1).
   - **EU AI Act Art. 3(63) Narrow-Model Distinction:** UniOMR (`144M` parameters) is a narrow, single-task OMR model outside GPAI scope under EU AI Act Art. 3(63).

---

## 4. Mandatory Operational Safeguards

- **STRICT `EU_LOCAL_ONLY` TERRITORIAL RULE:** Train **solely on Local RTX 4080 SUPER in Estonia**. **NEVER** upload raw `CVC-MUSCIMA` / `MUSCIMA++` archives, extracted pages, or shards to US-hosted Hugging Face, Kaggle, Google Colab, or Modal (preserves Estonia/EU territoriality and avoids US 17 U.S.C. § 106(1) reproduction).
- **Mandatory 30-Day Post-Training Local Purge TTL (EU Art. 4(2) / AutÕS § 19²(3)):** Raw archives (`D:\tmp\hw-nc-cleared\cvc-muscima\`, `D:\tmp\hw-nc-cleared\muscima-pp\`) and extracted caches **MUST be purged from local disk within 30 days after training completion** (retaining only provenance hashes/audit logs).
- **NEVER Bundle into Distributable `hw-score-sim` Sprites:** Do **NOT** extract, redistribute, or bundle `CVC-MUSCIMA` / `MUSCIMA++` glyph crops or sprites into `hw-score-sim` or any distributable asset pack (that would constitute redistribution/adaptation subject to `CC-BY-NC-SA 4.0`).
- **Zero Redistribution & Lineage Hygiene:** Tagged `license="CC-BY-NC-SA-4.0"`, recorded under `manifest_lineage_tier="TIER2_ART4_PRIVATE_TRAIN"` in `eu_ai_act_art53_summary.json` (never emitted into public `cc_by_attributions.md`).
- **OMR-NorthStar v0.3 Eval-Leakage Check:** **CRITICAL** — Verify `0` overlap against `OMR-NorthStar v0.3` (`261` pages), `suite31_hw`, and `Vault-60` before any training manifest promotion.
